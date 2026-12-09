"""Entrenamiento conjunto: realimentacion de CSI y posicion desde el mismo codeword.

Uso (desde src/)
    python train.py --save_path results/modelo.pt --history_out results/modelo.json
Sin argumentos entrena el modelo final (pliegue 0, 90 epocas, peso de la posicion 100).
"""

import json
import math
import os
import sys
import time

import numpy as np
import torch

from estimation import ancho_pilotos
from splits import denorm_xy
from processing import build_feeds
from model import MultiTaskAE
from model_multignb import MultiAnchorAE
from losses import _pares, nmse_per_sample, perdida_loc, perdida_rec, reparto_de
from options import dir_cache_alimentador, kw_de_args, parser

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def _fmt_hms(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


def set_random_state(seed=42, deterministic=True):
    """Fija las semillas. Con deterministic, la misma semilla da el mismo entrenamiento.
    CUBLAS_WORKSPACE_CONFIG tiene que estar puesta antes del primer uso de cuBLAS, por eso se
    fija tambien al importar el modulo."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.set_num_threads(1)


def sorteo_temporizacion(n, t1_ns, device="cpu"):
    """Error de temporizacion de recepcion del terminal, en taps de la rejilla de los pilotos
    (estimation.ancho_pilotos): gaussiana de media 0 y desviacion t1_ns, recortada a +-2 t1_ns
    (TR 38.857). Sale del generador global de torch. Devuelve un tensor (n,)."""
    t = torch.randn(n, device=device, dtype=torch.float64) * float(t1_ns)
    return t.clamp(-2.0 * float(t1_ns), 2.0 * float(t1_ns)) * 1e-9 * ancho_pilotos()


def desfase_retardo(ch, tau):
    """Retrasa cada muestra tau taps (tensor (B,), fraccionario; negativo adelanta) en el eje de
    retardo, el ultimo: rampa de fase exp(-j 2 pi k tau / N) en la DFT de N = 2 Nt puntos, con el
    eje rellenado de ceros para que lo que sale por un extremo no entre por el otro. Vale para la
    disposicion [re, im] del alimentador."""
    Nt = ch.shape[-1]
    N = 2 * Nt
    k = torch.fft.fftfreq(N, d=1.0 / N, device=ch.device, dtype=torch.float64)
    t = tau.to(ch.device, torch.float64).reshape(-1, *([1] * (ch.ndim - 1)))
    rampa = torch.exp(-2j * math.pi * k * t / N)
    y = torch.fft.ifft(torch.fft.fft(ch.double(), n=N, dim=-1) * rampa, dim=-1)[..., :Nt].real
    return y.to(ch.dtype)


class _Lotes:
    """Lotes de una particion de processing.Feed, sacados de tensores convertidos de una vez (la
    disposicion de Feed: [re puertos, im puertos] en el eje de canales). Los tensores van a la GPU
    si ocupan menos del 30 % de la memoria libre y, si no, se quedan en la CPU y cada lote se copia
    al pedirlo. shuffle baraja cada recorrido con `gen`. contra_ideal=False deja fuera el objetivo
    aparte (channel_tgt). Los elementos de cada lote van en el orden de Feed (canal, posicion,
    [magnitud], [mascara], [objetivo])."""

    def __init__(self, feed, device, batch_size, shuffle=False, drop_last=False, gen=None,
                 contra_ideal=True, en_gpu=None):
        assert not feed.return_flags, "_Lotes no lleva las banderas LOS e interior"
        idx = np.asarray(feed.indices)
        self.mask = feed.mask
        self.channel_tgt = feed.channel_tgt if contra_ideal else None
        self.bs, self.shuffle, self.drop_last, self.gen = int(batch_size), shuffle, drop_last, gen

        def real(c):
            # complejo (n, [n_gnb,] [n_rx,] Na, Nt) -> real (n, [n_gnb,] 2 n_rx, Na, Nt)
            t = torch.view_as_real(torch.from_numpy(np.ascontiguousarray(c[idx])))
            t = t.movedim(-1, 1 + feed.n_lead)
            return t.reshape(*t.shape[:1 + feed.n_lead], -1, *t.shape[-2:]).contiguous()
        ts = [real(feed.channel), torch.from_numpy(np.asarray(feed.xy[idx])).float()]
        if feed.use_magnitude:
            m = np.asarray(feed.mag[idx])
            ts.append(torch.from_numpy(m[:, None] if m.ndim == 1 else m).float())
        if feed.mask is not None:
            ts.append(torch.from_numpy(np.asarray(feed.mask[idx])))
        if self.channel_tgt is not None:
            ts.append(real(feed.channel_tgt))
        device = torch.device(device)
        if en_gpu is None:
            tam = sum(t.numel() * t.element_size() for t in ts)
            en_gpu = device.type == "cuda" and tam < 0.3 * torch.cuda.mem_get_info(device)[0]
        self.disp = device if en_gpu else torch.device("cpu")
        self.ts = [t.to(self.disp) for t in ts]

    def __len__(self):
        n = len(self.ts[0])
        return n // self.bs if self.drop_last else -(-n // self.bs)

    def __iter__(self):
        n = len(self.ts[0])
        orden = torch.randperm(n, generator=self.gen) if self.shuffle else torch.arange(n)
        fin = n - n % self.bs if self.drop_last else n
        for a in range(0, fin, self.bs):
            j = orden[a:a + self.bs].to(self.disp)
            yield tuple(t.index_select(0, j) for t in self.ts)


def _lote(batch, feed, device, use_magnitude):
    """(canal, xy, mag, mascara, objetivo) de un lote del alimentador, en `device`. mag None sin
    use_magnitude, mascara None con una estacion y objetivo None si el alimentador no trae
    objetivo aparte."""
    ch, xy = batch[0].to(device), batch[1].to(device)
    i = 2
    mag = None
    if use_magnitude:
        mag, i = batch[2].to(device), 3
    mask = batch[i].to(device) if getattr(feed, "mask", None) is not None else None
    tgt = batch[-1].to(device) if getattr(feed, "channel_tgt", None) is not None else None
    return ch, xy, mag, mask, tgt


def _pasa(net, x, mag, mask):
    """Paso hacia delante de cualquiera de los dos modelos (el multiestacion pide la mascara)."""
    return net(x, mag) if mask is None else net(x, mag, mask)


@torch.no_grad()
def evaluate(net, loader, feed, device, use_magnitude=True, eval_seed=12345, contra_ideal=True,
             error_temporizacion_ns=0.0):
    """Metricas de una particion: NMSE (dB), error de posicion (m) con sus percentiles, sigma media
    predicha y, en el multiestacion, los bits de realimentacion por terminal.

    contra_ideal: si el alimentador trae el canal ideal (entrada estimada), True mide contra el
    (la prueba, TR 38.843 cl. 6.2.1) y False contra la propia entrada, como la perdida de
    entrenamiento (la validacion que elige el punto de control). Con False las cifras contra el
    ideal salen aparte, como "nmse_ideal_db".
    error_temporizacion_ns: T1 del error de temporizacion (`sorteo_temporizacion`), que desplaza
    igual la entrada y el objetivo.
    Multiestacion: los bits de realimentacion son el codeword de cada estacion alcanzada mas el
    mapa de n_gnb bits que dice cuales son (TS 38.214, cl. 5.2.2.2.8).

    El ruido de evaluacion sale de una semilla fija (eval_seed) en un estado aleatorio aparte, que
    se restaura al salir: evaluar dos veces los mismos pesos da la misma cifra y el entrenamiento
    no consume ni cambia su secuencia aleatoria.
    """
    dev = torch.device(device)
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(eval_seed)
        net.eval()
        nmse_all, errs, sig_m_all, nmse_id, alcanzadas = [], [], [], [], []
        lo, hi = feed.pos_norm
        span_m = (np.asarray(feed.xy_max) - np.asarray(feed.xy_min)) / (hi - lo)
        for batch in loader:
            ch, xy, mag, mask, ideal = _lote(batch, feed, device, use_magnitude)
            if error_temporizacion_ns:
                tau = sorteo_temporizacion(ch.size(0), error_temporizacion_ns, ch.device)
                ch = desfase_retardo(ch, tau)
                ideal = None if ideal is None else desfase_retardo(ideal, tau)
            tgt = ideal if ideal is not None and contra_ideal else ch
            out = _pasa(net, ch, mag, mask)
            # reconstruccion por muestra (por par alcanzado en el multiestacion)
            csi_p, tgt_p = _pares(out["csi"], mask), _pares(tgt, mask)
            nmse_all.append(nmse_per_sample(csi_p, tgt_p).cpu().numpy())
            if mask is not None:
                alcanzadas.append(mask.sum(1).cpu().numpy())
            if ideal is not None and not contra_ideal:
                nmse_id.append(nmse_per_sample(csi_p, _pares(ideal, mask)).cpu().numpy())
            p = denorm_xy(out["xy"].cpu().numpy(), feed.xy_min, feed.xy_max, feed.pos_norm)
            t = denorm_xy(xy.cpu().numpy(), feed.xy_min, feed.xy_max, feed.pos_norm)
            errs.append(np.linalg.norm(p - t, axis=1))
            sig_norm = torch.exp(0.5 * out["xy_logvar"]).cpu().numpy()
            sig_m_all.append(sig_norm * span_m)          # sigma normalizada por eje -> metros
    nmse = np.concatenate(nmse_all)
    errs = np.concatenate(errs)
    res = {
        "nmse_db": float(10 * np.log10(nmse.mean())),
        "loc_mae_m": float(errs.mean()),
        "loc_p50_m": float(np.median(errs)),
        "loc_p67_m": float(np.percentile(errs, 67)),   # TR 38.843 cl. 6.4.1: 50, 67 y 80
        "loc_p80_m": float(np.percentile(errs, 80)),   # opcionales y 90 el de referencia
        "loc_p90_m": float(np.percentile(errs, 90)),
        "loc_sigma_m": float(np.concatenate(sig_m_all).mean()),
    }
    if nmse_id:
        res["nmse_ideal_db"] = float(10 * np.log10(np.concatenate(nmse_id).mean()))
    if alcanzadas and getattr(net, "code_bits", None):
        n_al = np.concatenate(alcanzadas)
        por_estacion = int(net.encoded_dim) * int(net.code_bits)
        res["bits_mapa_alcance"] = int(net.n_gnb)
        res["bits_codeword_por_estacion"] = por_estacion
        res["bits_realimentacion_medios"] = float(n_al.mean() * por_estacion + net.n_gnb)
        res["bits_realimentacion_max"] = int(net.n_gnb * por_estacion + net.n_gnb)
    return res


def train_multitask(data_dir="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue",
                    encoded_dim=349, epochs=90, lr=0.001850809223164088, batch_size=256,
                    warmup_epochs=5, angular_dft=True, use_magnitude=True, n_refine_nets=5,
                    weight_decay=0.0, task="joint", seed=42, save_path=None, verbose=True,
                    code_bits=2, training_schedule="joint", staged_splits=(0.4, 0.2, 0.4),
                    staged_ft_lr_factor=0.1, split_mode="geographic", split_block_m=25.0,
                    split_margin_m=5.0, csi_repr="explicit", fold=0, n_folds=5, split_seed=0,
                    est_snr_db=35.5, deterministic=True, n_taps=64, beta1=0.7530358955080361,
                    n_train=None, subset_seed=0, ema_decay=0.999, sin_prueba=False, sb_R=2,
                    n_gnb=None, cache_alimentador="auto", feeds=None, pesos_iniciales=None,
                    congela_codificador=False, pesos_parte="todo", precola=0, split_filas_ref=200000,
                    lr_reparto=0.001, reparto="fijo", peso_loc=100.0, loc_desde="codeword",
                    mag_rsrp_db=1.0, error_temporizacion_ns=0.0, ruido_etiquetas_m=0.0,
                    conserva_de=None):
    """Entrena y devuelve {"net", "history", "best", "test", "best_rec", "test_rec", "feeds"}.

    task: "joint" (las dos cabezas), "recon" (solo realimentacion de CSI) o "loc" (solo posicion).
    Las monotareas usan el mismo codificador.

    training_schedule (solo con task="joint"): "joint", un solo paso con calentamiento de solo
    reconstruccion y reparto entre las dos perdidas; "staged", los tres pasos de FLnet (Guo et al.,
    TWC 2024): 1 codificador y decodificador con la reconstruccion, 2 cabeza de posicion sobre el
    codificador congelado, 3 todo libre a lr * staged_ft_lr_factor; "staged_pos", el orden de
    FPNet: posicion, decodificador sobre el codificador congelado, ajuste. staged_splits = fraccion
    de epocas de cada paso.

    reparto: "fijo" (L_rec + peso_loc L_loc) o "incertidumbre" (log-varianzas aprendidas, con la
    tasa lr_reparto, o la de la red si es None). La perdida de reconstruccion es la NMSE contra la
    entrada (estimada si hay est_snr_db) y la de posicion, la MSE de la media mas la NLL gaussiana
    de una cabeza de sigma aparte.

    n_gnb: None, conjunto de una estacion y MultiTaskAE; un entero, las n_gnb primeras estaciones
    de un conjunto multiestacion y MultiAnchorAE. loc_desde "canal": la posicion se lee del canal
    reconstruido (una estacion).

    feeds = (tr, va, te) ya construidos, en lugar de construirlos desde data_dir.
    pesos_iniciales: punto de control cuyos pesos se cargan tras la inicializacion; pesos_parte
    elige si se carga la red entera, el codificador o el autocodificador. congela_codificador deja
    fijos el codificador (y, con pesos_parte "autocodificador", el decodificador).
    n_train: entrena con un subconjunto sorteado con subset_seed; validacion y prueba no cambian.
    ema_decay: media movil exponencial de los pesos (0 la desactiva); la validacion, los puntos de
    control y la prueba usan los pesos promediados.
    error_temporizacion_ns: T1 del error de temporizacion; cada muestra sortea el suyo y se
    desplazan igual la entrada y el objetivo. ruido_etiquetas_m: ruido gaussiano por eje (m) en las
    posiciones de entrenamiento y validacion; la prueba usa las verdaderas.
    conserva_de: otro conjunto con las mismas filas; solo se conservan los terminales que la
    estacion 0 alcanza en los dos.
    sin_prueba: no evalua la particion de prueba.
    """
    # todos los argumentos, para guardarlos con cada punto de control (la configuracion que
    # evaluation.load_model y evalua_pliegue leen)
    args_cfg = dict(locals())
    args_cfg["feeds"] = None
    assert task in ("joint", "recon", "loc")
    assert training_schedule in ("joint", "staged", "staged_pos")
    assert reparto in ("fijo", "incertidumbre")
    assert csi_repr in ("explicit", "precoding", "precoding_subband")
    assert n_gnb is None or loc_desde == "codeword", "multiestacion: la cabeza lee los codewords"
    staged = training_schedule in ("staged", "staged_pos")
    pos_primero = training_schedule == "staged_pos"
    assert not (staged and task != "joint"), "staged pide task='joint'"
    do_rec = task in ("joint", "recon")
    do_loc = task in ("joint", "loc")
    set_random_state(seed, deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if feeds is not None:
        tr, va, te = feeds
    else:
        # con n_gnb, las n_gnb primeras estaciones; sin el, una (la 0 de un conjunto de varias)
        tr, va, te = build_feeds(
            data_dir, n_gnb=None if n_gnb is None else int(n_gnb),
            angular_dft=angular_dft, use_magnitude=use_magnitude,
            split_mode=split_mode, split_block_m=split_block_m, split_margin_m=split_margin_m,
            csi_repr=csi_repr, fold=fold, n_folds=n_folds, split_seed=split_seed,
            split_filas_ref=split_filas_ref, est_snr_db=est_snr_db, n_taps=n_taps,
            est_objetivo_limpio=est_snr_db is not None, sb_R=sb_R, precola=precola,
            conserva_de=conserva_de, mag_rsrp_db=mag_rsrp_db,
            cache_dir=dir_cache_alimentador(data_dir, cache_alimentador))
    if n_train is not None and int(n_train) < len(tr):
        _sub = np.random.default_rng(subset_seed).choice(tr.indices, int(n_train), replace=False)
        print(f"[subconjunto] entrenamiento {len(tr)} -> {int(n_train)} (subset_seed {subset_seed})")
        tr.indices = np.sort(_sub)
    # con drop_last no habria ningun lote
    assert len(tr) >= batch_size, (f"{len(tr)} terminales de entrenamiento, menos que un lote de "
                                   f"{batch_size}: bajar --batch_size o subir --n_train")
    # los dos ultimos ejes son siempre puerto y retardo (o unidad de frecuencia); los puertos de
    # terminal y las polarizaciones los da el alimentador
    Nc, Nt = tr.channel.shape[-2], tr.channel.shape[-1]
    n_rx, n_pol = tr.n_rx, tr.n_pol
    if n_pol != 1 or n_rx != 1:
        print(f"[modelo] {n_pol} polarizaciones y {n_rx} puertos de terminal: la entrada del "
              f"convolucional pasa a ({2*n_rx*n_pol}, {Nc//n_pol}, {Nt})")
    # la perdida y la validacion son contra la propia entrada, no contra el canal ideal
    gen_lotes = torch.Generator().manual_seed(int(seed))
    train_loader = _Lotes(tr, device, batch_size, shuffle=True, drop_last=True, gen=gen_lotes,
                          contra_ideal=False)
    val_loader = _Lotes(va, device, batch_size)
    if ruido_etiquetas_m:
        # un sorteo por terminal, fijo en todas las epocas; la posicion va normalizada por eje
        _lo, _hi = tr.pos_norm
        _span = (np.asarray(tr.xy_max) - np.asarray(tr.xy_min)) / (_hi - _lo)       # metros por unidad
        _g = torch.Generator().manual_seed(int(seed) + 7)
        for _L in (train_loader, val_loader):
            _r = torch.randn(_L.ts[1].shape, generator=_g, dtype=torch.float64)
            _L.ts[1] = (_L.ts[1].double() + (_r * torch.from_numpy(float(ruido_etiquetas_m) / _span)
                                             ).to(_L.ts[1].device)).to(_L.ts[1].dtype)
        print(f"[etiquetas] ruido gaussiano de {ruido_etiquetas_m} m por eje en entrenamiento y validacion")

    opciones_red = dict(n_refine_nets=n_refine_nets, n_pol=n_pol, n_rx=n_rx,
                        use_magnitude=use_magnitude, code_bits=code_bits)
    if n_gnb is None:
        net = MultiTaskAE(encoded_dim, Nc, Nt, loc_desde=loc_desde, **opciones_red).to(device)
    else:
        net = MultiAnchorAE(encoded_dim, int(n_gnb), Nc, Nt, **opciones_red).to(device)
    # inicializacion Xavier normal en convoluciones y capas densas, sesgos a cero
    for _m in net.modules():
        if isinstance(_m, (torch.nn.Conv2d, torch.nn.Linear)):
            torch.nn.init.xavier_normal_(_m.weight)
            if _m.bias is not None:
                torch.nn.init.zeros_(_m.bias)
    if pesos_iniciales:
        sd = torch.load(pesos_iniciales, map_location=device)["model"]
        if pesos_parte in ("codificador", "autocodificador"):
            # el resto (decodificador y cabeza, o solo la cabeza) conserva la inicializacion
            partes = ("encoder.", "decoder.") if pesos_parte == "autocodificador" else "encoder."
            sd = {k: v for k, v in sd.items() if k.startswith(partes)}
            falta, sobra = net.load_state_dict(sd, strict=False)
            assert not sobra and sd and not any(k.split(".")[0] in {c.split(".")[0] for c in sd} for k in falta), (falta, sobra)
        else:
            net.load_state_dict(sd)
        print(f"[reajuste] pesos iniciales de {pesos_iniciales} ({pesos_parte}, {len(sd)} tensores)", flush=True)
    if congela_codificador:
        for q in list(net.encoder.parameters()) + (list(net.decoder.parameters()) if pesos_parte == "autocodificador" else []):
            q.requires_grad = False
    ema = None
    if ema_decay:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(float(ema_decay)),
                            use_buffers=True)
    net_ev = ema.module if ema is not None else net        # pesos que se validan y guardan
    uw = reparto_de(reparto, peso_loc).to(device) if task == "joint" else None
    ids_reparto = {id(q) for q in uw.parameters()} if uw is not None else set()

    def _adamw(parametros, lr_fase):
        # AdamW con los mismos beta y decaimiento en todas las fases. Las log-varianzas del reparto
        # no llevan decaimiento (lo llevarian hacia pesos iguales) y, con lr_reparto, su propia tasa
        # en la misma proporcion que la fase (lr_fase / lr).
        parametros = list(parametros)
        grupos = [dict(params=[q for q in parametros if id(q) not in ids_reparto],
                       weight_decay=weight_decay),
                  dict(params=[q for q in parametros if id(q) in ids_reparto], weight_decay=0.0)]
        if lr_reparto is not None:
            grupos[1]["lr"] = float(lr_reparto) * lr_fase / lr
        return torch.optim.AdamW([g for g in grupos if g["params"]], lr=lr_fase,
                                 betas=(beta1, 0.999), fused=device.type == "cuda")

    params = list(net.parameters())
    if uw is not None:
        params += list(uw.parameters())
    optimizer = _adamw(params, lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # staged: en cada fase se congela lo que toca y se crea otro optimizador
    p2_start = p3_start = epochs
    if staged:
        e1 = max(1, round(staged_splits[0] * epochs))
        e2 = max(1, round(staged_splits[1] * epochs))
        p2_start, p3_start = e1, min(e1 + e2, epochs)

        def _phase_setup(phase):
            """Congela los modulos de la fase y devuelve un optimizador nuevo para ella."""
            for p in net.parameters():
                p.requires_grad = True
            if phase == 2:                    # congela el codificador y el decodificador (FPNet: la cabeza)
                for p in net.encoder.parameters(): p.requires_grad = False
                for p in (net.loc_head if pos_primero else net.decoder).parameters(): p.requires_grad = False
                plist, cur_lr = list((net.decoder if pos_primero else net.loc_head).parameters()), lr
            elif phase == 3:                  # todo libre, ajuste con tasa baja
                plist, cur_lr = list(net.parameters()) + list(uw.parameters()), lr * staged_ft_lr_factor
            else:                             # fase 1: solo reconstruccion (FPNet: solo posicion)
                plist = list(net.encoder.parameters()) + list((net.loc_head if pos_primero else net.decoder).parameters())
                cur_lr = lr
            return _adamw([p for p in plist if p.requires_grad], cur_lr)
        cur_phase = 0

    if verbose:
        sched_tag = (f"staged P1<{p2_start} P2<{p3_start} P3(lrx{staged_ft_lr_factor})"
                     if staged else "joint")
        print(f"device={device}  Nc={Nc} Nt={Nt}  "
              f"{'' if n_gnb is None else f'n_gnb={n_gnb}  '}"
              f"eta=1/{2*n_rx*Nc*Nt//encoded_dim}  task={task}  "
              f"train/val/test={len(tr)}/{len(va)}/{len(te)}  schedule={sched_tag}")

    # el punto principal se elige por el error de posicion si se localiza, si no por la NMSE
    best_key = "loc_mae_m" if do_loc else "nmse_db"
    history = []
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    # lo que se guarda con cada punto de control: los argumentos y lo que se deduce de ellos
    cfg = dict(args_cfg, Nc=Nc, Nt=Nt, n_pol=n_pol, n_rx=n_rx)

    def _guarda(ruta, ep):
        os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
        torch.save({"model": net_ev.state_dict(), "epoch": ep, "cfg": cfg}, ruta)

    # dos puntos de control: el de menor error de posicion en validacion y, con las dos tareas, el
    # de mejor NMSE; solo entre epocas con la cabeza de posicion activa
    _raiz, _ext = os.path.splitext(save_path) if save_path else (None, None)
    puntos = [dict(clave=best_key, mejor={best_key: float("inf")}, estado=None, ruta=save_path),
              dict(clave="nmse_db", mejor={"nmse_db": float("inf")}, estado=None,
                   ruta=_raiz + "_mejor_nmse" + _ext if save_path else None)]
    if not (do_rec and do_loc):
        puntos = puntos[:1]

    def _actualiza(punto, val, epoch):
        # si la epoca mejora la clave del punto de control, copia los pesos y los guarda
        if val[punto["clave"]] < punto["mejor"][punto["clave"]]:
            punto["mejor"] = {**val, "epoch": epoch}
            punto["estado"] = {k: v.detach().clone() for k, v in net_ev.state_dict().items()}
            if punto["ruta"]:
                _guarda(punto["ruta"], epoch)
            return True
        return False

    t0 = time.time()
    for epoch in range(epochs):
        net.train()
        if congela_codificador:
            # congelado del todo: tampoco cambian las estadisticas de BatchNorm
            net.encoder.eval()
            if pesos_parte == "autocodificador":
                net.decoder.eval()
        if staged:
            phase = 1 if epoch < p2_start else (2 if epoch < p3_start else 3)
            if phase != cur_phase:
                optimizer = _phase_setup(phase)
                cur_phase = phase
            loc_on = True if pos_primero else phase >= 2
        else:
            # el conjunto calienta con solo reconstruccion; la monotarea de posicion, desde el principio
            loc_on = do_loc and (task != "joint" or epoch >= warmup_epochs)
        # suma en la GPU, sin sincronizar en cada lote; se lee al final de la epoca
        suma_rec, n_vistos = torch.zeros((), device=device), 0
        for batch in train_loader:
            ch, xy, mag, mask, _ = _lote(batch, train_loader, device, use_magnitude)
            if error_temporizacion_ns:                           # el mismo desfase a entrada y objetivo
                tau = sorteo_temporizacion(ch.size(0), error_temporizacion_ns, ch.device)
                ch = desfase_retardo(ch, tau)
            out = _pasa(net, ch, mag, mask)

            l_rec = perdida_rec(out["csi"], ch, mask)
            l_loc, l_sigma = perdida_loc(out, xy)

            if task == "recon":
                loss = l_rec
            elif task == "loc":
                loss = l_loc
            elif staged and phase == 1:
                loss = l_loc if pos_primero else l_rec
            elif staged and phase == 2:
                loss = l_rec if pos_primero else l_loc
            elif not loc_on:
                loss = l_rec                       # calentamiento de solo reconstruccion
            else:
                loss = uw([l_rec, l_loc])
            # el termino de sigma solo entrena la cabeza de log-varianza, no toca el equilibrio
            # entre tareas
            if loc_on:
                loss = loss + l_sigma

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update_parameters(net)

            suma_rec += l_rec.detach() * ch.size(0)
            n_vistos += ch.size(0)
        train_l_rec = float(suma_rec) / n_vistos
        if not staged:
            scheduler.step()                       # staged usa una tasa constante por fase

        val = evaluate(net_ev, val_loader, va, device, use_magnitude=use_magnitude,
                       contra_ideal=False, error_temporizacion_ns=error_temporizacion_ns)
        rec = {"epoch": epoch, "loc_on": loc_on,
               "train_nmse_db": 10 * np.log10(max(train_l_rec, 1e-12)),
               "train_l_rec": train_l_rec,
               **{f"val_{k}": v for k, v in val.items()}}
        if uw is not None:
            rec["w_rec"], rec["w_loc"] = uw.weights()
            rec["w_rec_eff"], rec["w_loc_eff"] = uw.effective_weights()
        history.append(rec)

        track = loc_on if do_loc else True   # la monotarea de reconstruccion sigue desde la epoca 0
        improved = False
        if track:
            improved = _actualiza(puntos[0], val, epoch)
            for p in puntos[1:]:
                _actualiza(p, val, epoch)

        if verbose:
            elapsed = time.time() - t0
            eta = elapsed / (epoch + 1) * (epochs - epoch - 1)
            tag = f"P{phase}" if staged else ("warmup" if not loc_on else task[:5])
            metric = (f"loc {val['loc_mae_m']:5.1f}m(p50 {val['loc_p50_m']:.1f})[sig{val['loc_sigma_m']:.1f}m]"
                      if do_loc else f"NMSE {val['nmse_db']:6.2f}dB")
            print(f"[{epoch+1:3d}/{epochs}|{tag}] {metric} | {elapsed/(epoch+1):4.1f}s/ep | "
                  f"elapsed {_fmt_hms(elapsed)} | ETA {_fmt_hms(eta)}{' *' if improved else ''}", flush=True)

    # la prueba se mide con los pesos de la mejor epoca en validacion, los mismos que guarda el
    # punto de control; primero el de mejor NMSE y despues el principal, que queda cargado en la
    # red que se devuelve
    best = puntos[0]["mejor"]
    best_rec_p = puntos[1] if len(puntos) > 1 and puntos[1]["estado"] is not None else None
    test_rec = test = None
    if not sin_prueba:
        del train_loader                # la prueba con sus propios lotes, tras soltar los del entrenamiento
        if device.type == "cuda":
            torch.cuda.empty_cache()
        test_loader = _Lotes(te, device, batch_size)
    if best_rec_p is not None and not sin_prueba:
        net.load_state_dict(best_rec_p["estado"])
        test_rec = evaluate(net, test_loader, te, device, use_magnitude=use_magnitude,
                            error_temporizacion_ns=error_temporizacion_ns)
    if puntos[0]["estado"] is not None:
        net.load_state_dict(puntos[0]["estado"])
    if not sin_prueba:
        test = evaluate(net, test_loader, te, device, use_magnitude=use_magnitude,
                        error_temporizacion_ns=error_temporizacion_ns)
    best_rec = best_rec_p["mejor"] if best_rec_p is not None else None
    if verbose:
        print(f"\n[task={task}] BEST val {best_key}={best.get(best_key, float('nan')):.2f} "
              f"@epoch {best['epoch'] + 1 if 'epoch' in best else '-'}")
        if test is None:
            print("[sin_prueba] la particion de prueba no se ha evaluado")
        else:
            print(f"TEST: NMSE {test['nmse_db']:.2f} dB | "
                  f"loc MAE {test['loc_mae_m']:.1f} m (CDF p50 {test['loc_p50_m']:.1f} / "
                  f"p67 {test['loc_p67_m']:.1f} / p80 {test['loc_p80_m']:.1f} / p90 {test['loc_p90_m']:.1f})")
        if test_rec is not None:
            print(f"TEST (punto de control de mejor NMSE, epoca {best_rec['epoch'] + 1}): "
                  f"NMSE {test_rec['nmse_db']:.2f} dB | loc MAE {test_rec['loc_mae_m']:.1f} m "
                  f"(p50 {test_rec['loc_p50_m']:.1f} / p90 {test_rec['loc_p90_m']:.1f})")
    return {"net": net, "history": history, "best": best, "test": test,
            "best_rec": best_rec, "test_rec": test_rec, "feeds": (tr, va, te)}


if __name__ == "__main__":
    args = parser().parse_args()
    history_out = args.history_out
    _res = train_multitask(**kw_de_args(args))

    if history_out:
        os.makedirs(os.path.dirname(history_out) or ".", exist_ok=True)
        with open(history_out, "w") as _f:
            json.dump({"argv": sys.argv, "args": vars(args),
                       "history": _res["history"], "best": _res["best"],
                       "best_rec": _res.get("best_rec"), "test_rec": _res.get("test_rec"),
                       "test": _res["test"],
                       "tamanos": dict(zip(("entrenamiento", "validacion", "prueba"),
                                           (len(f) for f in _res["feeds"])))}, _f, indent=1)
