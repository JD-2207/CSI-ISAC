"""Evaluacion por terminal de un modelo conjunto entrenado en un pliegue: NMSE, SGCS por capa, tasa
MU-MIMO frente al eType-II de Rel-16, posicion con su incertidumbre y, opcionalmente, errores de bit
en el codeword, error de temporizacion y desplazamiento de la potencia.

Ejecutar desde src/:
    python exp/evalua_pliegue.py --ckpt checkpoint/<pesos>.pt [--particion val]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import (N_RB, a_complejo, bordes_subbanda, canal_por_rb, capas,  # noqa: E402
                        deshace_angular, load_model, normaliza_filas, pct, por_bloque,
                        reortogonaliza, sgcs, sgcs_unidad, tasas, unidades_de_canal,
                        unidades_de_capas)
from loading import estacion0, lista_shards  # noqa: E402
from losses import escala_sigma_de, nmse_per_sample  # noqa: E402
from options import dir_cache_alimentador  # noqa: E402
from processing import build_feeds  # noqa: E402
from representation import fija_fase_haz, subband_edges  # noqa: E402
from splits import denorm_xy  # noqa: E402


def desplaza_taps(x, k):
    """Retrasa (k > 0) o adelanta (k < 0) la entrada k taps en el eje de retardo, rellenando con
    ceros: error de temporizacion de k/B (10,17 ns por tap en la rejilla de los pilotos)."""
    if k == 0:
        return x
    y = torch.zeros_like(x)
    if k > 0:
        y[..., k:] = x[..., :-k]
    else:
        y[..., :k] = x[..., -k:]
    return y


def paso(net, x, mag, cfg, p_bit=0.0, gen=None):
    """Pasada del modelo; con p_bit > 0 invierte cada bit del codeword cuantizado con probabilidad
    p_bit antes del decodificador y de la cabeza (enlace de retorno con errores). Requiere codeword
    cuantizado."""
    if not p_bit:
        return net(x, mag)
    b = int(cfg.get("code_bits") or 0)
    assert b, "errores de bit: requiere code_bits"
    # codeword cuantizado como enteros de b bits
    z = torch.round(net.codifica(x) * (2 ** b - 1)).to(torch.int64)
    for j in range(b):
        flip = (torch.rand(z.shape, generator=gen, device=z.device) < p_bit).to(torch.int64)
        z = z ^ (flip << j)
    return net.cabezas(z.float() / (2 ** b - 1), mag)


def lee_conjunto(data_dir, idx, ventana, rbs, guarda_rb, edges_u=None, precola=0):
    """Recorre los shards y devuelve, para los terminales `idx` (indices del conjunto), de la
    estacion 0 (loading.estacion0): (etiquetas y ToA, cola, capas por bloque del canal completo,
    canal completo por bloque de los terminales `guarda_rb` (para la tasa), vector de cada unidad de
    frecuencia `edges_u` del canal completo).

    `cola` es la energia que la ventana de entrada deja fuera, relativa a la de dentro. Los taps son
    los de la rejilla de los pilotos. `precola`: el giro de P taps del entrenamiento, para que la
    verdad y la ventana esten en la misma referencia de tiempo que la red."""
    shards = lista_shards(data_dir)
    pos = {int(i): n for n, i in enumerate(idx)}
    pos_rb = {int(i): n for n, i in enumerate(guarda_rb)}
    m = len(idx)
    out = dict(los=np.zeros(m, bool), indoor=np.zeros(m, bool), direct=np.zeros(m, bool),
               toa=np.full(m, np.nan), log10_norma=np.zeros(m, np.float32))
    V_full = Hf_rb = cola = U_full = None
    a = 0
    t0 = time.time()
    for ns, s in enumerate(shards):
        z = np.load(s)
        n = z["los"].shape[0]
        sel = [i for i in range(a, a + n) if i in pos]
        if sel:
            dst = np.array([pos[i] for i in sel])
            loc = np.array(sel) - a
            out["los"][dst] = estacion0(z["los"][loc])
            out["indoor"][dst] = z["indoor"][loc]
            if "direct" in z.files:
                out["direct"][dst] = estacion0(z["direct"][loc])
            if "toa" in z.files:
                out["toa"][dst] = estacion0(z["toa"][loc])
            H = estacion0(z["H"][loc])
            if precola:
                H = np.roll(H, int(precola), axis=-1)
            if H.ndim == 3:
                H = H[:, None]
            e = (np.abs(H) ** 2).reshape(len(loc), -1, H.shape[-1]).sum(1)
            out["log10_norma"][dst] = 0.5 * np.log10(e.sum(1) + 1e-30)
            if V_full is None:
                cola = np.zeros(m)
                V_full = np.zeros((m, len(rbs), H.shape[1], H.shape[2]), np.complex64)
                Hf_rb = np.zeros((len(guarda_rb), len(rbs), H.shape[1], H.shape[2]), np.complex64)
                if edges_u is not None:
                    U_full = np.zeros((m, H.shape[1], H.shape[2], len(edges_u) - 1), np.complex64)
            cola[dst] = e[:, ventana:].sum(1) / np.maximum(e[:, :ventana].sum(1), 1e-30)
            Hf = canal_por_rb(H, rbs)
            V_full[dst] = capas(Hf)
            if edges_u is not None:
                U_full[dst] = unidades_de_canal(canal_por_rb(H, np.arange(N_RB)), edges_u)
            for q, i in enumerate(sel):
                if i in pos_rb:
                    Hf_rb[pos_rb[i]] = Hf[q]
        a += n
        if ns % 40 == 0:
            print(f"  shard {ns + 1}/{len(shards)} ({time.time() - t0:.0f} s)", flush=True)
    return out, cola, V_full, Hf_rb, U_full


def lee_conjunto_cache(cache_dir, data_dir, idx, ventana, rbs, guarda_rb, edges_u=None,
                       medida=None, precola=0):
    """`lee_conjunto` con cache en disco, porque lo que saca del conjunto no depende del modelo. Con
    `medida` = (SNR, est_seed), ademas la medida por bloque de los terminales `guarda_rb`
    (estimation.estimate_rb_rows), la entrada del eType-II; sin ella, None. La huella junta los
    terminales, los bloques, las unidades, la ventana, la medida, el conjunto (meta.json y nombre,
    tamano y fecha de cada shard) y el codigo de este fichero, de evaluation.py y del alimentador.
    Sin cache_dir, sin cache."""
    import loading
    import estimation
    import representation
    import splits
    import processing

    def _medida():
        return (None if medida is None else
                estimation.estimate_rb_rows(data_dir, guarda_rb, float(medida[0]), est_seed=int(medida[1]),
                                            precola=precola))
    if not cache_dir:
        return lee_conjunto(data_dir, idx, ventana, rbs, guarda_rb, edges_u, precola) + (_medida(),)
    import hashlib
    import evaluation
    h = hashlib.sha1()
    for a in (idx, rbs, guarda_rb, np.zeros(0) if edges_u is None else edges_u):
        h.update(np.ascontiguousarray(np.asarray(a, np.int64)).tobytes() + b"|")
    h.update(f"{ventana}|{medida}|{precola}|".encode())
    with open(os.path.join(data_dir, "meta.json"), "rb") as f:
        h.update(f.read())
    for s in lista_shards(data_dir):
        h.update(f"{os.path.basename(s)}:{os.path.getsize(s)}:{os.stat(s).st_mtime_ns}".encode())
    for fuente in (os.path.abspath(__file__), os.path.abspath(evaluation.__file__),
                   *(os.path.abspath(m.__file__) for m in (processing, loading, estimation,
                                                           representation, splits))):
        with open(fuente, "rb") as f:
            h.update(f.read())
    ruta = os.path.join(cache_dir, "verdad_" + h.hexdigest()[:16] + ".npz")
    claves = ("cola", "V_full", "Hf_rb", "U_full", "H_medida")
    if os.path.exists(ruta):
        z = np.load(ruta)
        extra = {k[6:]: z[k] for k in z.files if k.startswith("extra_")}
        print(f"  canal completo y etiquetas de la cache {ruta}", flush=True)
        return (extra,) + tuple(z[k] if k in z.files else None for k in claves)
    res = lee_conjunto(data_dir, idx, ventana, rbs, guarda_rb, edges_u, precola)
    if medida is not None:
        t0 = time.time()
        print("  medida por bloque de los terminales de la tasa (entrada del eType-II)", flush=True)
        res = res + (_medida(),)
        print(f"  medida en {time.time() - t0:.0f} s", flush=True)
    else:
        res = res + (None,)
    guarda = {f"extra_{k}": v for k, v in res[0].items()}
    guarda.update({k: v for k, v in zip(claves, res[1:]) if v is not None})
    os.makedirs(cache_dir, exist_ok=True)
    tmp = ruta[:-4] + ".tmp.npz"
    np.savez(tmp, **guarda)
    os.replace(tmp, ruta)
    print(f"  canal completo y etiquetas guardados en la cache {ruta}", flush=True)
    return res


def feeds_de_cfg(cfg, data_dir, est_snr_db):
    """Los feeds (entrenamiento, validacion, prueba) de la configuracion de un punto de control, con
    el ruido de estimacion `est_snr_db` (None, canal ideal)."""
    return build_feeds(
        data_dir, angular_dft=cfg.get("angular_dft", True),
        use_magnitude=cfg.get("use_magnitude", True),
        split_mode=cfg.get("split_mode", "geographic"),
        # celda y banda del entrenamiento: con otras, la particion seria otra
        split_block_m=cfg.get("split_block_m", 25.0), split_margin_m=cfg.get("split_margin_m", 5.0),
        csi_repr=cfg.get("csi_repr", "explicit"), est_snr_db=est_snr_db,
        est_seed=cfg.get("est_seed", 0), n_taps=cfg.get("n_taps"), fold=cfg.get("fold"),
        n_folds=cfg.get("n_folds", 5), split_seed=cfg.get("split_seed", 0),
        split_filas_ref=cfg.get("split_filas_ref"),
        pos_escala=cfg.get("pos_escala", "conjunto"), est_objetivo_limpio=est_snr_db is not None,
        sb_R=int(cfg.get("sb_R", 2)), precola=int(cfg.get("precola", 0)),
        conserva_de=cfg.get("conserva_de"), mag_rsrp_db=cfg.get("mag_rsrp_db"),
        cache_dir=dir_cache_alimentador(data_dir, cfg.get("cache_alimentador", "auto")))


def a_unidades(R, rbs_todos, edges_u, explicito, bloque=512):
    """Reconstruccion en el retardo (m, n_rx, Na, L) -> vector de cada unidad (m, R, Na, N3) como
    conj(v_l), por tramos (el canal de todos los bloques no cabe entero en memoria)."""
    out = []
    for a in range(0, len(R), bloque):
        Crb = canal_por_rb(R[a:a + bloque], rbs_todos)
        out.append(unidades_de_canal(Crb, edges_u) if explicito
                   else unidades_de_capas(normaliza_filas(Crb), edges_u))
    return np.concatenate(out)


def resume_capas(x):
    """Media y percentiles por capa de x (m, R)."""
    return {f"capa{l + 1}": dict(media=float(x[:, l].mean()), **pct(x[:, l]))
            for l in range(x.shape[1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", default=None, help="por defecto el del checkpoint")
    ap.add_argument("--particion", default="test", choices=["test", "val"])
    ap.add_argument("--rb_stride", type=int, default=4, help="un bloque de recursos de cada N")
    ap.add_argument("--n_tasa", type=int, default=2000, help="terminales para la tasa (0 = no)")
    ap.add_argument("--K", default="4,6",
                    help="terminales por grupo, uno o una lista (con rango 2, 8 y 12 capas, los "
                         "ejemplos de maximo de capas MU de TR 38.843 Tabla 6.2.1-1); el primero es "
                         "la fila 'tasa'")
    ap.add_argument("--rate_snr", default="20,0,10,30",
                    help="SNR (dB) de la tasa, una o una lista; la primera es la fila 'tasa'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sin_etype2", action="store_true",
                    help="no evaluar el eType-II de rango R sobre los terminales de la tasa")
    ap.add_argument("--r16_param_comb", type=int, default=6, choices=range(1, 9),
                    help="paramCombination del eType-II (TS 38.214 Tabla 5.2.2.2.5-1)")
    ap.add_argument("--r16_R", type=int, default=2, choices=[1, 2],
                    help="numberOfPMI-SubbandsPerCQI-Subband: 1 (N3 = 18) o 2 (N3 = 35)")
    ap.add_argument("--errores_bit", type=float, default=0.0,
                    help="probabilidad de error por bit del codeword cuantizado")
    ap.add_argument("--desplaza_taps", type=int, default=0,
                    help="error de temporizacion en taps (10,17 ns cada uno en la rejilla de los pilotos)")
    ap.add_argument("--desfase_potencia_db", type=float, default=0.0,
                    help="desplazamiento de potencia (dB) sobre la log-magnitud de la cabeza")
    ap.add_argument("--est_snr_db", default="ckpt",
                    help="SNR de estimacion (dB por RE del terminal mediano) en la evaluacion: "
                         "'ckpt' = la del entrenamiento, 'none' = canal ideal, o un valor. Con "
                         "estimacion, la NMSE se mide frente al canal limpio")
    ap.add_argument("--out", default=None, help="prefijo de salida (.npz y .json)")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, cfg = load_model(args.ckpt, dev)
    assert cfg.get("n_gnb") is None, "punto de control multiestacion: evalua_pliegue es de una estacion"
    data_dir = args.data_dir or cfg.get("data_dir")
    assert data_dir, "el checkpoint no guarda data_dir: pasalo con --data_dir"
    meta = json.load(open(os.path.join(data_dir, "meta.json")))
    n_rows, n_cols, n_pol = int(meta["n_tx_rows"]), int(meta["n_tx_cols"]), int(meta.get("n_pol", 1))
    n_rx = int(cfg.get("n_rx", 1))
    explicito = cfg.get("csi_repr", "explicit") == "explicit"
    precod = cfg.get("csi_repr", "explicit") == "precoding"
    sb = cfg.get("csi_repr", "explicit") == "precoding_subband"
    angular = cfg.get("angular_dft", True)

    def a_puertos(t):
        """Salida o entrada del modelo (B, 2 n_rx, Na, Nt) -> complejo en puertos de antena."""
        c = a_complejo(t, n_rx)
        return deshace_angular(c, n_rows, n_cols, n_pol) if angular else c
    edges_sb = subband_edges(int(cfg.get("sb_R", 2))) if sb else None
    assert not (sb and args.desplaza_taps), "--desplaza_taps no aplica a la matriz por subbanda"
    print(f"{args.ckpt}\n  datos {data_dir} | pliegue {cfg.get('fold')} de {cfg.get('n_folds')} "
          f"(semilla de particion {cfg.get('split_seed')}) | {args.particion}")

    est_eval = (cfg.get("est_snr_db") if args.est_snr_db == "ckpt"
                else None if args.est_snr_db.lower() == "none" else float(args.est_snr_db))
    print(f"  estimacion de canal en la evaluacion: {est_eval} dB "
          f"(entrenamiento: {cfg.get('est_snr_db')} dB)")
    feeds = feeds_de_cfg(cfg, data_dir, est_eval)
    Ks = [int(k) for k in str(args.K).split(",")]
    snrs = [float(v) for v in str(args.rate_snr).split(",")]
    fe = feeds[2 if args.particion == "test" else 1]
    idx = fe.raw_index[fe.indices]
    m = len(idx)
    lo, hi = fe.pos_norm
    span = (np.asarray(fe.xy_max) - np.asarray(fe.xy_min)) / (hi - lo)

    # ---- terminales de la tasa y del comparador
    rbs = np.arange(0, N_RB, args.rb_stride)
    rng = np.random.default_rng(args.seed)
    sub = np.sort(rng.choice(m, min(args.n_tasa, m), replace=False)) if args.n_tasa else np.zeros(0, int)

    # ---- pasada del modelo
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=dev).manual_seed(args.seed + 1)
    usa_mag = cfg.get("use_magnitude", True)
    esc_sig = escala_sigma_de(cfg.get("loc_loss", "nll_decoupled"))   # sigma como desviacion tipica
    xy_t, xy_p, sig, nmse, zs, recon = [], [], [], [], [], []
    with torch.no_grad():
        for lote in DataLoader(fe, batch_size=256):
            ch = lote[0].to(dev)
            mag = lote[2].to(dev) if usa_mag else None
            x_in = desplaza_taps(ch, args.desplaza_taps)
            if args.desfase_potencia_db and mag is not None:
                mag = mag + args.desfase_potencia_db / 20.0 / float(fe.mag_std)
            o = paso(net, x_in, mag, cfg, args.errores_bit, gen)
            tgt = lote[-1].to(dev) if fe.channel_tgt is not None else ch
            nmse.append(nmse_per_sample(o["csi"], tgt).cpu().numpy())
            xy_t.append(denorm_xy(lote[1].numpy(), fe.xy_min, fe.xy_max, fe.pos_norm))
            xy_p.append(denorm_xy(o["xy"].cpu().numpy(), fe.xy_min, fe.xy_max, fe.pos_norm))
            if "xy_logvar" in o:
                sig.append(esc_sig * torch.exp(0.5 * o["xy_logvar"]).cpu().numpy() * span)
            zs.append(o["z"].cpu().numpy())
            if explicito or precod or sb:
                recon.append(a_puertos(o["csi"]).astype(np.complex64))
    xy_t, xy_p = np.concatenate(xy_t), np.concatenate(xy_p)
    err = np.linalg.norm(xy_p - xy_t, axis=1)
    nmse = np.concatenate(nmse)
    z = np.concatenate(zs)
    if cfg.get("code_bits"):
        z = np.round(z * (2 ** int(cfg["code_bits"]) - 1)).astype(np.uint8)
    else:
        z = z.astype(np.float16)
    # tasa_sub: posiciones (en la particion) de los terminales de la tasa y del eType-II
    res = dict(idx=idx, xy=xy_t, xy_hat=xy_p, err_m=err, nmse64=nmse, z=z, tasa_sub=sub)
    if sig:
        res["sigma_m"] = np.concatenate(sig)

    # ---- lo que el alimentador no carga: etiquetas, ToA, cola y canal completo
    ventana = fe.channel.shape[-1]
    print(f"  {m} terminales; leyendo el conjunto para etiquetas y canal completo", flush=True)
    # unidades de frecuencia: las de la matriz por subbanda si el modelo lo es
    edges_u = edges_sb if sb else subband_edges(args.r16_R)
    medida = (None if est_eval is None or args.sin_etype2 or not len(sub)
              else (est_eval, int(cfg.get("est_seed", 0))))
    extra, cola, V_full, Hf_rb, U_full, H_medida = lee_conjunto_cache(
        dir_cache_alimentador(data_dir, cfg.get("cache_alimentador", "auto")), data_dir, idx,
        ventana, rbs, idx[sub], edges_u, medida, int(cfg.get("precola", 0)))
    res.update(extra)
    # comparador: eType-II de rango R (Rel-16, doble polarizacion) sobre los mismos terminales y
    # bloques que la tasa, a partir de la medida por bloque con el ruido de la entrada de la red (o
    # el canal verdadero sin estimacion), la misma con cualquier representacion
    V_t2, info_t2 = None, None
    if len(sub) and n_pol == 2 and not args.sin_etype2:
        from baselines import r16_dualpol_rank
        R_t2 = args.r16_R
        # (n, RB, n_rx, Na) en los bloques muestreados
        H_t2 = Hf_rb if H_medida is None else np.transpose(H_medida, (0, 3, 1, 2))[:, rbs]
        # capas por bloque con la fase fijada, porque el eType-II las promedia por subbanda
        Vin = fija_fase_haz(capas(H_t2))                                       # (n, RB, R, Na)
        edges = bordes_subbanda(rbs, args.r16_R)
        Vq, bits_t2 = r16_dualpol_rank(np.transpose(Vin, (0, 2, 3, 1)).astype(np.complex64),
                                       n_rows, n_cols, edges, param_comb=args.r16_param_comb, R=R_t2)
        V_t2 = normaliza_filas(np.transpose(Vq, (0, 3, 1, 2)))
        # el eType-II da el mismo vector en todos los bloques de una unidad: el del primero; con
        # la matriz por subbanda, solo si sus unidades son las del eType-II
        mismas = not sb or int(cfg.get("sb_R", 2)) == args.r16_R
        if not mismas:
            print(f"  AVISO: el modelo usa R = {cfg.get('sb_R', 2)} y el eType-II --r16_R "
                  f"{args.r16_R}: sin SGCS por unidad del eType-II")
        U_t2 = np.conj(Vq[..., edges[:-1]]) if mismas and np.all(np.diff(edges) > 0) else None
        res["sgcs_etype2_sub"] = sgcs(V_full[sub], V_t2).astype(np.float32)
        if U_t2 is not None and U_full is not None:
            res["sgcs_unidad_etype2_sub"] = sgcs_unidad(U_full[sub], U_t2).astype(np.float32)
        info_t2 = dict(bits=int(np.max(bits_t2)), param_comb=args.r16_param_comb,
                       R=R_t2,
                       n3=int(len(edges) - 1),
                       entrada=("canal verdadero" if H_medida is None
                                else f"medida por bloque a {est_eval} dB"),
                       sgcs={f"capa{l + 1}": float(res["sgcs_etype2_sub"][:, l].mean())
                             for l in range(res["sgcs_etype2_sub"].shape[1])})
        if "sgcs_unidad_etype2_sub" in res:
            info_t2["sgcs_unidad"] = {f"capa{l + 1}": float(res["sgcs_unidad_etype2_sub"][:, l].mean())
                                      for l in range(res["sgcs_unidad_etype2_sub"].shape[1])}
    resumen = dict(ckpt=args.ckpt, data_dir=data_dir, particion=args.particion,
                   est_snr_db_eval=est_eval,
                   perturbacion=dict(errores_bit=args.errores_bit, desplaza_taps=args.desplaza_taps,
                                     desfase_potencia_db=args.desfase_potencia_db),
                   n=int(m), cfg={k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool, type(None)))},
                   nmse64_db=float(10 * np.log10(nmse.mean())),
                   loc=dict(media_m=float(err.mean()), **pct(err, (50, 67, 80, 90))))
    if sig:
        resumen["loc"]["sigma_media_m"] = float(res["sigma_m"].mean())
    for nombre, mk in (("los", res["los"]), ("nlos", ~res["los"])):
        if mk.any():
            resumen[f"loc_{nombre}"] = dict(n=int(mk.sum()), **pct(err[mk], (50, 90)))
            resumen[f"nmse64_db_{nombre}"] = float(10 * np.log10(nmse[mk].mean()))

    if explicito:
        Hr = np.concatenate(recon)
        V_hat = capas(canal_por_rb(Hr, rbs))
        # verdad sobre la ventana: el objetivo del alimentador, sin la transformada angular
        H64 = []
        for lote in DataLoader(fe, batch_size=256):
            _v = lote[-1] if fe.channel_tgt is not None else lote[0]
            H64.append(a_puertos(_v))
        H64 = np.concatenate(H64)
        V64 = capas(canal_por_rb(H64, rbs))
        res["sgcs64"] = sgcs(V64, V_hat).astype(np.float32)
        resumen["sgcs64"] = {f"capa{l + 1}": dict(media=float(res["sgcs64"][:, l].mean()),
                                                   **pct(res["sgcs64"][:, l]))
                             for l in range(res["sgcs64"].shape[1])}
        res["cola"] = cola.astype(np.float32)
        res["nmse_completo"] = ((nmse + cola) / (1 + cola)).astype(np.float32)
        res["sgcs_completo"] = sgcs(V_full, V_hat).astype(np.float32)
        res["sgcs_techo64"] = sgcs(V_full, V64).astype(np.float32)
        resumen["nmse_completo_db"] = float(10 * np.log10(res["nmse_completo"].mean()))
        for clave in ("sgcs_completo", "sgcs_techo64"):
            resumen[clave] = {f"capa{l + 1}": dict(media=float(res[clave][:, l].mean()),
                                                   **pct(res[clave][:, l]))
                              for l in range(res[clave].shape[1])}
        if len(sub):
            t0 = time.time()
            comparados = [("perfecto", V_full[sub]), ("aprendido", V_hat[sub])]
            if V_t2 is not None:
                comparados.append(("etype2", V_t2))
            resumen.update(tasas(Hf_rb, comparados, Ks, snrs, args.seed, sub, res,
                                 con_delta_c=True))
            print(f"  tasa en {time.time() - t0:.0f} s", flush=True)
    elif precod or sb:
        # matriz de precodificacion: la salida son las capas conj(v_l) en angulo-retardo
        # (representation.precoding_delay), que se llevan a cada bloque de recursos y se conjugan,
        # o por subbanda (representation.subband_from_rb), donde cada bloque toma su unidad. Las
        # capas del objetivo verdadero frente a las del canal completo dan el techo de la
        # representacion.
        Ht = []
        for lote in DataLoader(fe, batch_size=256):
            _v = lote[-1] if fe.channel_tgt is not None else lote[0]
            Ht.append(a_puertos(_v))
        Ht = np.concatenate(Ht)
        if sb:
            V_hat = por_bloque(np.concatenate(recon), rbs, edges_sb)
            V_tgt = por_bloque(Ht, rbs, edges_sb)
        else:
            Hr = np.concatenate(recon)
            V_hat = normaliza_filas(np.conj(canal_por_rb(Hr, rbs)))
            V_tgt = normaliza_filas(np.conj(canal_por_rb(Ht, rbs)))
        V_hat_qr = reortogonaliza(V_hat)
        for clave, V in (("sgcs_objetivo_1b", V_tgt), ("sgcs_completo", V_hat),
                         ("sgcs_completo_reortogonalizado", V_hat_qr)):
            res[clave] = sgcs(V_full, V).astype(np.float32)
            resumen[clave] = {f"capa{l + 1}": dict(media=float(res[clave][:, l].mean()),
                                                   **pct(res[clave][:, l]))
                              for l in range(res[clave].shape[1])}
        print("  SGCS del objetivo frente al canal completo, capa 1:",
              round(resumen["sgcs_objetivo_1b"]["capa1"]["media"], 4))
        if len(sub):
            comparados = [("perfecto", V_full[sub]), ("aprendido", V_hat[sub]),
                          ("aprendido_reortogonalizado", V_hat_qr[sub])]
            if V_t2 is not None:
                comparados.append(("etype2", V_t2))
            resumen.update(tasas(Hf_rb, comparados, Ks, snrs, args.seed, sub, res))

    # SGCS frente al vector de cada unidad de frecuencia (TR 38.843)
    if U_full is not None and (explicito or precod or sb):
        Rc = np.concatenate(recon)
        if sb:
            U_hat = Rc
            # el objetivo por subbanda tiene que dar ~1
            res["sgcs_unidad_objetivo"] = sgcs_unidad(U_full, Ht).astype(np.float32)
            resumen["sgcs_unidad_objetivo"] = resume_capas(res["sgcs_unidad_objetivo"])
        else:
            U_hat = a_unidades(Rc, np.arange(N_RB), edges_u, explicito)
        res["sgcs_unidad"] = sgcs_unidad(U_full, U_hat).astype(np.float32)
        resumen["sgcs_unidad"] = resume_capas(res["sgcs_unidad"])
        resumen["sgcs_unidad"]["n3"] = int(len(edges_u) - 1)
    if info_t2 is not None:
        resumen["etype2"] = info_t2
        if "sgcs_unidad" in res:
            resumen["etype2"]["sgcs_unidad_aprendido_mismos_terminales"] = {
                f"capa{l + 1}": float(res["sgcs_unidad"][sub][:, l].mean())
                for l in range(res["sgcs_unidad"].shape[1])}
        if "sgcs_completo" in res:
            resumen["etype2"]["sgcs_aprendido_mismos_terminales"] = {
                f"capa{l + 1}": float(res["sgcs_completo"][sub][:, l].mean())
                for l in range(res["sgcs_completo"].shape[1])}
    out = args.out or os.path.join(
        "results", "pliegues", os.path.splitext(os.path.basename(args.ckpt))[0] + f"_{args.particion}")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez_compressed(out + ".npz", **res)
    json.dump(resumen, open(out + ".json", "w"), indent=1)
    print(json.dumps({k: v for k, v in resumen.items() if k != "cfg"}, indent=1))
    print(f"guardado {out}.npz y .json")


if __name__ == "__main__":
    main()
