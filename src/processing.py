"""Alimentador de los conjuntos de shards (.npz + meta.json) de gen_sionna, gen_deepmimo y gen_cdl.

Aqui va solo el flujo: build_feeds (una estacion o, con n_gnb, varias), la cache, `_build` con sus dos
pasadas por los shards y el Dataset. La lectura de los shards esta en loading.py, la rejilla de la
CSI-RS y la estimacion en estimation.py, la representacion en representation.py y las particiones en
splits.py.
"""

import hashlib
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from loading import MIN_RSRP_DBM, estacion0, lista_shards, load_shards, potencia_re, rsrp_dbm
from estimation import pide_rejilla_pilotos
from representation import _clean_target, _process, _represent, subband_edges
from splits import _scale_xy, _split


def build_feeds(data_dir, angular_dft=True, n_taps=None, use_magnitude=True, return_flags=False,
                split_mode="geographic", split_block_m=25.0, split_margin_m=5.0,
                csi_repr="explicit", est_snr_db=None, est_seed=0,
                fold=None, n_folds=5, split_seed=0, pos_escala="conjunto",
                est_objetivo_limpio=False, sb_R=2, n_gnb=None, precola=0,
                split_filas_ref=None, conserva_de=None, mag_rsrp_db=1.0, cache_dir=None):
    """Conjunto -> feeds (entrenamiento, validacion, prueba).

    `n_gnb`: None, una estacion (la del conjunto o, en uno de varias, la 0); un entero, las n_gnb
    primeras estaciones de un conjunto de varias, con por muestra canal (n_gnb, 2*n_rx, Na, Nt),
    log-magnitud (n_gnb,) y mascara de alcance (n_gnb,).
    `n_taps`: ventana de taps del canal, [..., :n_taps]; None, todos.
    `csi_repr`: "explicit" canal explicito en angular-retardo; "precoding" matriz de precodificacion en
    angular-retardo; "precoding_subband" matriz de precodificacion por subbanda, en frecuencia, con las
    N3 unidades del eType-II para `sb_R` (35 con R = 2, 18 con R = 1).
    `fold`: None, un sorteo unico; un entero en [0, n_folds), validacion cruzada por bloques
    (split_mode "geographic") o aleatoria. Las particiones las fija `split_seed`.
    `est_snr_db`: SNR por elemento de recurso del terminal mediano del ruido de estimacion
    (`estimate_channel`); None, canal ideal.
    `est_objetivo_limpio`: con est_snr_db, el objetivo es el canal ideal girado con la fase de la
    entrada.
    `pos_escala`: "conjunto" escala cada eje con xy_min/xy_max del meta.json; "sector" usa el cuadrado
    que contiene el sector de la generacion.
    `precola`: P taps; la ventana empieza P taps antes del 0, girando cada canal P taps en el retardo.
    `split_filas_ref`: N; el reparto de las celdas geograficas sale solo de los terminales de las N
    primeras filas y las celdas nuevas van al entrenamiento; None, de todos.
    `conserva_de`: otro conjunto con las mismas filas; solo se conservan los terminales que alcanzan la
    estacion 0 en los dos. None, solo el propio.
    `mag_rsrp_db`: paso en dB con que la log-magnitud se cuantiza como L1-RSRP (`cuantiza_log_mag`);
    None, continua.
    `cache_dir`: guarda ahi las particiones ya procesadas y las lee en las llamadas siguientes con las
    mismas opciones; None, sin cache.

    Se quitan los terminales que no alcanzan la estacion 0 (RSRP por debajo de MIN_RSRP_DBM o canal de
    norma nula)."""
    # las opciones de `_build` son todos los argumentos menos data_dir, cache_dir y n_gnb
    opc = dict(locals())
    del opc["data_dir"], opc["cache_dir"], opc["n_gnb"]
    return _con_cache(cache_dir, data_dir, n_gnb, opc)


# arrays por terminal que comparten las tres particiones, y valores que se guardan aparte
_CACHE_ARRAYS = ("channel", "channel_tgt", "mask", "xy", "mag", "los", "indoor", "raw_index")
_CACHE_VALORES = ("use_magnitude", "return_flags", "xy_min", "xy_max", "mag_mean", "mag_std", "n_pol")


def _clave_cache(data_dir, n_gnb, opc):
    """Huella de las opciones, del conjunto (meta.json y nombre, tamano y fecha de cada shard) y del
    codigo del alimentador (este fichero y los cuatro modulos de sus pasos)."""
    opc = dict(opc, n_gnb=n_gnb)
    h = hashlib.sha1(json.dumps(opc, sort_keys=True, default=str).encode())
    with open(os.path.join(data_dir, "meta.json"), "rb") as f:
        h.update(f.read())
    for s in lista_shards(data_dir):
        h.update(f"{os.path.basename(s)}:{os.path.getsize(s)}:{os.stat(s).st_mtime_ns}".encode())
    aqui = os.path.dirname(os.path.abspath(__file__))
    for m in ("processing", "loading", "estimation", "representation", "splits"):
        with open(os.path.join(aqui, m + ".py"), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16], opc


def _con_cache(cache_dir, data_dir, n_gnb, opc):
    """`_build` con cache en disco. Sin cache_dir, `_build` tal cual. Con el, si hay una entrada con la
    misma huella (`_clave_cache`) se leen sus arrays; si no, se construye y se guarda en un directorio
    temporal que se renombra al final, para no leer nunca una entrada a medias."""
    if not cache_dir:
        return _build(data_dir, n_gnb, **opc)
    clave, opc_clave = _clave_cache(data_dir, n_gnb, opc)
    d = os.path.join(cache_dir, clave)
    if os.path.isdir(d):
        with open(os.path.join(d, "valores.json")) as f:
            val = json.load(f)
        arr = {k: np.load(os.path.join(d, k + ".npy")) for k in _CACHE_ARRAYS
               if os.path.exists(os.path.join(d, k + ".npy"))}
        comun = {k: arr.get(k) for k in _CACHE_ARRAYS if k != "raw_index"}
        for k in ("xy_min", "xy_max", "mag_mean", "mag_std"):
            v = val[k]
            comun[k] = np.asarray(v, np.float32) if isinstance(v, list) else v
        comun.update(use_magnitude=val["use_magnitude"], return_flags=val["return_flags"],
                     n_pol=val["n_pol"])
        feeds = tuple(Feed(indices=np.load(os.path.join(d, f"indices_{p}.npy")), **comun)
                      for p in ("train", "val", "test"))
        for f in feeds:
            f.raw_index = arr["raw_index"]
        print(f"[dataset] particiones de la cache {d}: train {len(feeds[0])} | val {len(feeds[1])} "
              f"| test {len(feeds[2])}", flush=True)
        return feeds
    feeds = _build(data_dir, n_gnb, **opc)
    tmp = d + ".tmp"
    os.makedirs(tmp, exist_ok=True)
    f0 = feeds[0]
    for k in _CACHE_ARRAYS:
        v = getattr(f0, k, None)
        if v is not None:
            np.save(os.path.join(tmp, k + ".npy"), np.asarray(v))
    for p, f in zip(("train", "val", "test"), feeds):
        np.save(os.path.join(tmp, f"indices_{p}.npy"), np.asarray(f.indices))
    val = {}
    for k in _CACHE_VALORES:
        v = getattr(f0, k)
        val[k] = np.asarray(v).tolist() if isinstance(v, (np.ndarray, tuple, list)) else v
    with open(os.path.join(tmp, "valores.json"), "w") as f:
        json.dump(val, f)
    with open(os.path.join(tmp, "opciones.json"), "w") as f:
        json.dump(dict(opc_clave, data_dir=os.path.abspath(data_dir)), f, indent=1, default=str)
    os.replace(tmp, d)
    print(f"[dataset] particiones guardadas en la cache {d}", flush=True)
    return feeds


def _build(data_dir, n_gnb, angular_dft, n_taps, use_magnitude, return_flags, split_mode,
           split_block_m, split_margin_m, csi_repr, est_snr_db, est_seed, fold, n_folds, split_seed,
           pos_escala, est_objetivo_limpio, sb_R, precola, split_filas_ref, conserva_de, mag_rsrp_db):
    """El alimentador de los dos modelos: n_gnb None, una estacion; un entero, las n_gnb primeras de un
    conjunto multiestacion (una estacion es el caso n_gnb = 1 sin mascara). Lee el conjunto dos
    veces, shard a shard, sin tener nunca los taps de todos los terminales en memoria:

      1.a pasada (`_lee_norma`): norma y potencia de cada (terminal, estacion) -> alcance,
          terminales conservados y potencia de referencia del ruido de estimacion;
      2.a pasada (`_lee_canal`): por shard y estacion, objetivo ideal, representacion y estimacion
          (`_represent`) y `_process`, solo de los conservados -> escala de la posicion ->
          particion -> log-magnitud tipificada por estacion con el entrenamiento.

    Un terminal alcanza la estacion g si su RSRP desde ella (`rsrp_dbm`, con todos los taps) es al
    menos MIN_RSRP_DBM y la norma de su canal no es nula. Se conservan los que alcanzan la estacion 0,
    con independencia de n_gnb, para que 1 frente a varias estaciones compare los mismos terminales. La
    estimacion usa la semilla est_seed + g por estacion, y como potencia de referencia la mediana de
    la de los terminales que la estacion 0 alcanza; las estaciones no alcanzadas se ponen a cero."""
    is_multi = n_gnb is not None
    tag = "[dataset/mgnb]" if is_multi else "[dataset]"

    assert csi_repr in ("explicit", "precoding", "precoding_subband"), f"bad csi_repr {csi_repr!r}"
    assert pos_escala in ("conjunto", "sector"), f"pos_escala {pos_escala!r}"
    assert not (est_objetivo_limpio and est_snr_db is None), "objetivo limpio requiere est_snr_db"

    edges = subband_edges(sb_R) if csi_repr == "precoding_subband" else None
    # ventana de taps como corte [..., :win]
    win = None if n_taps is None else int(n_taps)
    meta = _lee_meta(data_dir, n_gnb)

    # 1.a pasada: norma y potencia, (M, n_gnb)
    norm, pot, xy, los, indoor = _lee_norma(data_dir, n_gnb)
    # desde aqui n_g es el numero de estaciones leidas (1 con una estacion)
    M, n_g = norm.shape

    # alcance de cada estacion
    mask = (norm > 0) & (rsrp_dbm(pot) >= MIN_RSRP_DBM)
    if conserva_de is not None:
        # ademas, que la estacion 0 los alcance en el otro conjunto (mismas filas)
        norm_o, pot_o, xy_o, _, _ = _lee_norma(conserva_de, n_gnb)
        assert norm_o.shape[0] == M and np.allclose(xy_o, xy), f"conserva_de {conserva_de}: otras filas"
        otro = (norm_o[:, 0] > 0) & (rsrp_dbm(pot_o[:, 0]) >= MIN_RSRP_DBM)
        print(f"{tag} conserva_de {conserva_de}: {int((mask[:, 0] & ~otro).sum())} mas fuera "
              f"(no llegan a la estacion 0 en el otro conjunto)")
        mask[:, 0] &= otro
    keep = mask[:, 0]
    n_drop = int((~keep).sum())
    if n_drop:
        print(f"{tag} dropped {n_drop}/{M} UEs not reaching gNB0 (RSRP < {MIN_RSRP_DBM} dBm or null norm)")
    mask_kept = mask[keep]
    if is_multi:
        reach_frac = mask_kept.mean(axis=0)
        print(f"{tag} kept {len(mask_kept)} UEs | per-anchor reach "
              f"{', '.join(f'gNB{g}={reach_frac[g]*100:.0f}%' for g in range(n_g))} | "
              f"both/all={float((mask_kept.all(axis=1)).mean())*100:.0f}%")
    # potencia de referencia del ruido de estimacion: la mediana de la estacion 0 entre los terminales
    # que la alcanzan, la misma para todas las estaciones (el ruido es el del receptor del terminal)
    p_ref = float(np.median(pot[mask[:, 0], 0])) if est_snr_db is not None else None

    # 2.a pasada: representacion y estimacion de los conservados
    H_proc, log_mag, mse, target = _lee_canal(
        data_dir, n_gnb, meta, mask, keep, win, csi_repr, edges, est_snr_db, est_seed, p_ref,
        est_objetivo_limpio, angular_dft, precola, mag_rsrp_db)
    if est_snr_db is not None:
        for g in range(n_g):
            _p10, _p50, _p90 = np.percentile(mse[mask_kept[:, g], g], [10, 50, 90])
            print(f"{tag} channel-estimation noise (gNB{g}): {est_snr_db} dB per resource element "
                  f"at the median UE of gNB0, CDM 8 -> relative MSE p10={_p10:.2e} p50={_p50:.2e} "
                  f"p90={_p90:.2e}")
    if not keep.all():
        xy, los, indoor = xy[keep], los[keep], indoor[keep]
    # fila del conjunto de cada terminal conservado, para cruzar las predicciones con lo que el
    # alimentador no carga
    raw_index = np.flatnonzero(keep)
    # terminales que fijan el reparto de las celdas: los de las split_filas_ref primeras filas
    ref = None if split_filas_ref is None else raw_index < int(split_filas_ref)
    if ref is not None:
        print(f"{tag} reparto de celdas con las {int(split_filas_ref)} primeras filas del conjunto: "
              f"{int(ref.sum())} de {len(ref)} terminales conservados")

    # posicion y particion, por terminal y compartidas por todas las estaciones
    xy_norm, xy_min, xy_max = _scale_xy(xy, meta, pos_escala)
    # estratos de los pliegues geograficos: vision directa (de la estacion 0), interior y mitad lejana
    # (distancia a la estacion 0 por encima de la mediana de los terminales que fijan el reparto)
    d_g = np.linalg.norm(xy - np.asarray(meta["gnb_pos"][:2], np.float64), axis=1)
    d_med = np.median(d_g if ref is None else d_g[ref])
    estratos = np.column_stack([los if los.ndim == 1 else los[:, 0], indoor,
                                d_g > d_med]).astype(np.int64)
    train, val, test = _split(xy, split_mode, split_block_m, split_margin_m,
                              fold, n_folds, split_seed, estratos, ref)

    # log-magnitud tipificada por estacion solo con los terminales de entrenamiento que la alcanzan;
    # 0, el valor medio, para los que no la alcanzan
    mag_mean = np.zeros(n_g, np.float32)
    mag_std = np.ones(n_g, np.float32)
    mag_z = np.zeros(log_mag.shape, np.float32)
    for g in range(n_g):
        train_g = train[mask_kept[train, g]]
        mean_g, std_g = 0.0, 1.0
        if len(train_g):
            mean_g = float(log_mag[train_g, g].mean())
            std_g = float(log_mag[train_g, g].std() + 1e-8)
        mag_mean[g], mag_std[g] = mean_g, std_g
        mag_z[:, g] = np.where(mask_kept[:, g], (log_mag[:, g] - mean_g) / std_g, 0.0)

    # las tres particiones con los mismos arrays y sus indices; con una estacion, sin el eje de
    # estaciones ni mascara, y la media y desviacion como numeros
    if is_multi:
        common = dict(channel=H_proc, mag=mag_z, mask=mask_kept, mag_mean=mag_mean,
                      mag_std=mag_std, channel_tgt=target)
    else:
        common = dict(channel=H_proc[:, 0], mag=mag_z[:, 0], mask=None,
                      mag_mean=float(mag_mean[0]), mag_std=float(mag_std[0]),
                      channel_tgt=target[:, 0] if target is not None else None)
    common.update(xy=xy_norm, los=los, indoor=indoor, use_magnitude=use_magnitude,
                  return_flags=return_flags, xy_min=xy_min, xy_max=xy_max,
                  n_pol=int(meta.get("n_pol", 1)))
    feeds = tuple(Feed(indices=ix, **common) for ix in (train, val, test))
    for f in feeds:
        f.raw_index = raw_index
    return feeds


def _lee_meta(data_dir, n_gnb):
    """El meta.json del conjunto, comprobado en la rejilla de los pilotos. Sin n_gnb, de un conjunto de
    varias estaciones se lee la 0 como conjunto de una: su posicion pasa a gnb_pos."""
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    pide_rejilla_pilotos(meta)
    if n_gnb is None and int(meta.get("n_gnb", 1)) > 1:
        meta = dict(meta, gnb_pos=list(meta["gnbs"][0]["pos"]), n_gnb=1, estacion=0)
    return meta


def _eje_estaciones(H_shard, n_gnb):
    """El H de un shard con el eje de estaciones en la posicion 1, (m, n_gnb, [n_rx,] Na, L). Con n_gnb
    None, la estacion 0 de un conjunto de varias o el de una tal cual, con un eje de tamano 1. Con un
    entero, se intercambian los ejes 1 y 2 del (m, n_rx, n_gnb_guardadas, Na, L) del generador y se
    quedan las n_gnb primeras."""
    if n_gnb is None:
        return estacion0(H_shard)[:, None]
    if H_shard.ndim != 5:
        raise ValueError(f"se espera H multiestacion (M, n_rx, n_gnb, Na, L); llega {H_shard.shape}")
    H_shard = np.ascontiguousarray(np.moveaxis(H_shard, 1, 2))
    if not 1 <= n_gnb <= H_shard.shape[1]:
        raise ValueError(f"n_gnb={n_gnb} out of range 1..{H_shard.shape[1]}")
    return H_shard[:, :n_gnb]


def _lee_norma(data_dir, n_gnb):
    """1.a pasada de `_build`: de cada (terminal, estacion), la norma del canal explicito con todos los
    puertos y taps y su potencia por elemento de recurso (`potencia_re`). Devuelve (norm (M, n_gnb),
    pot (M, n_gnb), xy (M, 2) en metros, los (M,) o (M, n_gnb), indoor (M,))."""
    def norma_y_potencia(H_shard):
        H_shard = _eje_estaciones(H_shard, n_gnb)
        norm = np.linalg.norm(H_shard.reshape(H_shard.shape[0], H_shard.shape[1], -1), axis=2)
        return norm, potencia_re(H_shard)
    (norm, pot), xy, los, indoor = load_shards(data_dir, norma_y_potencia)
    # los con el mismo eje de estaciones que el canal
    los = los[:, :n_gnb] if n_gnb is not None else estacion0(los)
    return norm, pot, xy, los, indoor


def _lee_canal(data_dir, n_gnb, meta, mask, keep, win, csi_repr, edges, est_snr_db, est_seed,
               p_ref, est_objetivo_limpio, angular_dft, precola, mag_rsrp_db):
    """2.a pasada de `_build`: cada shard, estacion a estacion, pasa por objetivo ideal (`_clean_target`,
    con est_objetivo_limpio), representacion y estimacion (`_represent`) y `_process`. Las estaciones
    que el terminal no alcanza (mask) se ponen a cero, canal y log-magnitud. Solo se copian las filas
    de `keep`. Con precola, cada shard se gira antes P taps en el retardo.

    Devuelve (H_proc (K, n_gnb, [n_rx,] Na, N) complex64, log_mag (K, n_gnb) float32, mse (K, n_gnb)
    error relativo de la estimacion (0 sin ella), target como H_proc o None), con K = keep.sum()."""
    M = len(keep)

    def canal(H_shard, a):
        H_shard = _eje_estaciones(H_shard, n_gnb)
        if precola:
            H_shard = np.roll(H_shard, int(precola), axis=-1)
        m = H_shard.shape[0]
        alcanza = mask[a:a + m]
        H_l, mag_l, mse_l, tgt_l = [], [], [], []
        for g in range(H_shard.shape[1]):
            H_g = H_shard[:, g]
            target_g = (_clean_target(H_g, win, csi_repr, edges=edges)
                        if est_objetivo_limpio else None)
            H_rep, norm_g, mse_g = _represent(H_g, csi_repr, win, edges, est_snr_db,
                                              est_seed + g, p_ref, fila0=a, n_total=M)
            # las filas sin alcance dan NaN, que se ponen a cero a continuacion
            with np.errstate(divide="ignore", invalid="ignore"):
                H_n, mag_g, tgt_n = _process(H_rep, target_g, meta, angular_dft, norm_g,
                                             mag_rsrp_db, n_pares=int(np.prod(H_g.shape[1:-1])))
            fuera = ~alcanza[:, g]
            H_n[fuera] = 0
            mag_g[fuera] = 0.0
            if tgt_n is not None:
                tgt_n[fuera] = 0
            H_l.append(H_n)
            mag_l.append(mag_g)
            mse_l.append(mse_g if mse_g is not None else np.zeros(m))
            tgt_l.append(tgt_n)
        out = (np.stack(H_l, 1), np.stack(mag_l, 1), np.stack(mse_l, 1))
        return out + (np.stack(tgt_l, 1),) if est_objetivo_limpio else out

    partes, *_ = load_shards(data_dir, canal, fila0=True, conserva=keep)
    target = partes[3] if est_objetivo_limpio else None
    return partes[0], partes[1], partes[2], target


class Feed(Dataset):
    """Dataset de los dos alimentadores. El preprocesado se hace una vez sobre todo el conjunto y cada
    particion solo indexa los mismos arrays. Por muestra:

      canal     (2*n_rx, Na, Nt), o (n_gnb, 2*n_rx, Na, Nt) por estacion si hay `mask`
      xy        (2,)   normalizada
      [mag      (1,) o (n_gnb,)] log-magnitud tipificada, con use_magnitude (0 donde no alcanza)
      [mask     (n_gnb,)]  alcance de cada estacion, solo multiestacion
      [flags    (2,)]  [los (de la estacion 0), indoor], con return_flags
      [objetivo]       con la forma del canal, el ultimo
    """

    def __init__(self, channel, xy, mag, los, indoor, indices, use_magnitude=True, return_flags=False,
                 xy_min=None, xy_max=None, mag_mean=0.0, mag_std=1.0, channel_tgt=None, mask=None,
                 n_pol=1):
        # referencias, no copias: las tres particiones comparten los arrays y solo cambian indices
        self.channel = channel          # complex64 (M, [n_gnb,] [n_rx,] Na, Nt) procesado
        # canal ideal, objetivo de reconstruccion cuando la entrada es la estimacion
        self.channel_tgt = channel_tgt
        self.mask = mask                # bool (M, n_gnb) alcance, o None con una estacion
        # ejes delante del canal de un terminal: el de estaciones en el multiestacion
        self.n_lead = 0 if mask is None else 1
        # puertos de terminal (eje presente solo con mas de uno) y polarizaciones de la estacion
        self.n_rx = channel.shape[1 + self.n_lead] if channel.ndim == 4 + self.n_lead else 1
        self.n_pol = n_pol
        self.xy = xy                    # float32 (M, 2) normalizada
        self.mag = mag                  # float32 (M,) o (M, n_gnb) log-magnitud tipificada
        self.los = los                  # bool (M,) o (M, n_gnb) visibilidad directa
        self.indoor = indoor            # bool (M,) terminal en interior
        self.indices = np.asarray(indices)      # terminales de esta particion
        self.use_magnitude = use_magnitude
        self.return_flags = return_flags
        # lo necesario para deshacer las escalas (mag_mean y mag_std son (n_gnb,) en el multiestacion)
        self.xy_min, self.xy_max, self.pos_norm = xy_min, xy_max, (0.0, 1.0)
        self.mag_mean, self.mag_std = mag_mean, mag_std

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        out = [_to_tensor(self.channel[j], self.n_lead), torch.from_numpy(self.xy[j]).float()]
        if self.use_magnitude:
            out.append(torch.from_numpy(np.atleast_1d(self.mag[j])).float())
        if self.mask is not None:
            out.append(torch.from_numpy(self.mask[j]))
        if self.return_flags:
            los_j = self.los[j] if self.los.ndim == 1 else self.los[j, 0]
            out.append(torch.tensor([bool(los_j), bool(self.indoor[j])], dtype=torch.bool))
        if self.channel_tgt is not None:
            out.append(_to_tensor(self.channel_tgt[j], self.n_lead))
        return tuple(out)


def _to_tensor(c, n_lead=0):
    """Complejo (*lead, [n_rx,] Na, Nt) -> real (*lead, 2*n_rx, Na, Nt) con el orden
    [re-rx0, re-rx1, im-rx0, im-rx1]. n_lead = ejes delante del canal (1 con el de estaciones)."""
    ch = torch.view_as_real(torch.from_numpy(c))
    ch = ch.movedim(-1, n_lead).contiguous().float()
    return ch.reshape(*ch.shape[:n_lead], -1, *ch.shape[-2:])
