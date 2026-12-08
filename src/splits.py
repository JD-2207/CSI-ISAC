"""La posicion y las particiones: la escala de [X, Y] a [0, 1] y su inversa, la particion aleatoria y
la geografica (celdas en pliegues equilibrados, validacion y banda de guarda).
"""

import numpy as np


def _scale_xy(xy, meta, pos_escala):
    """Min-max de la posicion a [0, 1] con los extremos de `_xy_bounds`. Devuelve (xy_norm, xy_min, xy_max)."""
    xy_min, xy_max = _xy_bounds(meta, pos_escala)
    xy_norm = (xy - xy_min) / (xy_max - xy_min + 1e-12)
    return xy_norm.astype(np.float32), xy_min, xy_max


def _split(xy, split_mode, split_block_m, split_margin_m, fold, n_folds, split_seed, estratos, ref):
    """Particion (entrenamiento, validacion, prueba): geografica por celdas (`split_geo`) con
    split_mode="geographic", aleatoria por terminal (`split_random`) con cualquier otro valor."""
    if split_mode == "geographic":
        return split_geo(xy, (0.8, 0.1, 0.1), split_block_m, split_margin_m, fold=fold,
                         n_folds=n_folds, split_seed=split_seed, estratos=estratos, ref=ref)
    return split_random(len(xy), (0.8, 0.1, 0.1), fold=fold, n_folds=n_folds, split_seed=split_seed)


def split_geo(xy, split=(0.8, 0.1, 0.1), split_block_m=25.0, split_margin_m=5.0,
              fold=None, n_folds=5, split_seed=0, estratos=None, ref=None):
    """Reparto geografico por celdas de `split_block_m` metros: una celda entera cae en una sola
    particion, de modo que ningun terminal de prueba comparte celda con uno de entrenamiento.

    Banda de guarda: se quitan del entrenamiento los terminales a menos de `split_margin_m` de uno de
    validacion o de prueba. Sin fold, un sorteo de las celdas con split_seed. Con fold, validacion
    cruzada con las celdas repartidas en pliegues equilibrados en terminales y en `estratos` (M, k),
    enteros 0/1 por terminal (obligatorios con fold); el pliegue `fold` es la prueba y una parte
    equilibrada de las demas celdas la validacion.
    `ref`: booleano (M,), los terminales que fijan el reparto. Las celdas, sus pliegues y la validacion
    salen solo de ellos y cada terminal hereda el papel de su celda; las celdas sin ninguno van al
    entrenamiento. None, todos.
    Devuelve (train, val, test)."""
    # float64 para que floor(xy / bloque) no dependa del redondeo de float32 en los bordes de celda
    xy = np.asarray(xy, np.float64)
    cell = np.floor(xy / split_block_m).astype(np.int64)
    ref = np.ones(len(xy), bool) if ref is None else np.asarray(ref, bool)
    assert ref.shape == (len(xy),), f"ref {ref.shape} frente a {len(xy)} terminales"
    # celdas distintas de los terminales de referencia y, para cada uno, el numero de su celda
    uniq, inv_ref = np.unique(cell[ref], axis=0, return_inverse=True)
    inv_ref = np.asarray(inv_ref).reshape(-1)
    # numero de celda de todos los terminales (-1 si su celda no tiene terminales de referencia),
    # por busqueda en las celdas ordenadas: cx * W + cy conserva el orden lexicografico de np.unique
    c0_ = cell.min(0)
    W = int(cell[:, 1].max() - c0_[1]) + 1
    codigo = (cell[:, 0] - c0_[0]) * W + (cell[:, 1] - c0_[1])
    codigo_u = (uniq[:, 0] - c0_[0]) * W + (uniq[:, 1] - c0_[1])
    pos = np.minimum(np.searchsorted(codigo_u, codigo), len(codigo_u) - 1)
    inv = np.where(codigo_u[pos] == codigo, pos, -1)
    n_nuevas = len(np.unique(codigo[inv < 0]))
    if n_nuevas:
        print(f"[dataset] {n_nuevas} celdas sin terminales de referencia ({int((inv < 0).sum())} "
              f"terminales): al entrenamiento")
    if fold is None:
        # una puntuacion aleatoria por celda, heredada por sus terminales; las celdas nuevas, 0
        rng = np.random.default_rng(split_seed)
        score = np.where(inv >= 0, rng.random(len(uniq))[np.maximum(inv, 0)], 0.0)
        c0, c1 = split[0], split[0] + split[1]
        train = np.where(score < c0)[0]
        val = np.where((score >= c0) & (score < c1))[0]
        test = np.where(score >= c1)[0]
    else:
        assert 0 <= int(fold) < int(n_folds), f"fold {fold} fuera de [0, {n_folds})"
        assert estratos is not None, "los pliegues piden estratos"
        estratos = np.asarray(estratos)
        # terminales de referencia por celda, en total y de cada estrato
        counts = np.bincount(inv_ref, minlength=len(uniq))
        por_estrato = np.stack([np.bincount(inv_ref, weights=estratos[ref, j], minlength=len(uniq))
                                for j in range(estratos.shape[1])], 1)
        cell_fold = _cell_folds(counts, int(n_folds), split_seed, por_estrato)
        # validacion: una de las partes equilibradas en que se reparten las celdas que no son de
        # prueba (9 con la fraccion 0,1 / 0,9)
        resto = np.where(cell_fold != int(fold))[0]
        n_partes = max(2, int(round((split[0] + split[1]) / split[1])))
        parte = _cell_folds(counts[resto], n_partes, [int(split_seed), int(fold)], por_estrato[resto])
        val_cells = resto[parte == 0]
        # papel de cada celda: 0 entrenamiento, 1 validacion, 2 prueba; las celdas nuevas, entrenamiento
        role = np.zeros(len(uniq), np.int64)
        role[val_cells] = 1
        role[cell_fold == int(fold)] = 2
        role_ue = np.where(inv >= 0, role[np.maximum(inv, 0)], 0)
        train = np.where(role_ue == 0)[0]
        val = np.where(role_ue == 1)[0]
        test = np.where(role_ue == 2)[0]
        print(f"[dataset] validacion cruzada geografica: pliegue {fold}/{n_folds} "
              f"(split_seed {split_seed}), {len(uniq)} celdas, terminales por pliegue "
              f"{np.bincount(cell_fold[inv[inv >= 0]], minlength=int(n_folds)).tolist()}")
    # banda de guarda: fuera los de entrenamiento a menos de split_margin_m de validacion o prueba
    if split_margin_m > 0 and len(train) and (len(val) + len(test)):
        eval_idx = np.concatenate([val, test])
        dist = _min_dist(xy[train], xy[eval_idx])
        kept = train[dist >= split_margin_m]
        print(f"[dataset] geographic split (block={split_block_m:g}m, margin={split_margin_m:g}m, "
              f"guard on train): train {len(train)} -> {len(kept)} ({len(train)-len(kept)} dropped "
              f"near val/test) | val {len(val)} | test {len(test)}")
        return kept, val, test
    print(f"[dataset] geographic split (block={split_block_m:g}m): "
          f"train {len(train)} | val {len(val)} | test {len(test)}")
    return train, val, test


def split_random(n, split=(0.8, 0.1, 0.1), fold=None, n_folds=5, split_seed=0):
    """Reparto aleatorio por terminal. Sin fold, un sorteo con split_seed. Con fold, validacion
    cruzada aleatoria: cada terminal es de prueba en exactamente un pliegue, sin banda de guarda."""
    if fold is None:
        rng = np.random.default_rng(split_seed)
        idx = rng.permutation(n)
        n_tr = int(n * split[0])
        n_va = int(n * split[1])
        return idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
    assert 0 <= int(fold) < int(n_folds), f"fold {fold} fuera de [0, {n_folds})"
    folds = np.array_split(np.random.default_rng(split_seed).permutation(n), int(n_folds))
    test = np.sort(folds[int(fold)])
    # el resto se reparte entre validacion y entrenamiento
    rest = np.concatenate([q for k, q in enumerate(folds) if k != int(fold)])
    perm = np.random.default_rng([int(split_seed), int(fold)]).permutation(rest)
    n_va = int(round(len(rest) * split[1] / (split[0] + split[1])))
    val, train = np.sort(perm[:n_va]), np.sort(perm[n_va:])
    print(f"[dataset] validacion cruzada aleatoria: pliegue {fold}/{n_folds} "
          f"(split_seed {split_seed}): train {len(train)} | val {len(val)} | test {len(test)}")
    return train, val, test


def _xy_bounds(meta, pos_escala="conjunto"):
    """Extremos (xy_min, xy_max) del escalado min-max de la posicion: "conjunto", los del meta.json
    por eje; "sector", el cuadrado que contiene el sector anular de la generacion (estacion
    principal, acimut +- apertura/2, radios r_min y r_max), con el mismo factor en los dos ejes.
    Sin las claves del sector, cae a "conjunto"."""
    xy_min = np.asarray(meta["xy_min"], np.float32)
    xy_max = np.asarray(meta["xy_max"], np.float32)
    if pos_escala == "conjunto":
        return xy_min, xy_max
    keys = ("gnb_pos", "gnb_azimuth_deg", "sector_span_deg", "sector_r_min", "sector_r_max")
    if not all(k in meta for k in keys):
        print("[dataset] AVISO: sin datos del sector en meta.json; escalado por el conjunto")
        return xy_min, xy_max
    gx, gy = float(meta["gnb_pos"][0]), float(meta["gnb_pos"][1])
    az, ap = float(meta["gnb_azimuth_deg"]), float(meta["sector_span_deg"])
    r0, r1 = float(meta["sector_r_min"]), float(meta["sector_r_max"])
    # puntos de los arcos interior y exterior, con los multiplos de 90 grados que caen dentro (ahi
    # estan los extremos exactos de cos y sin)
    ang = list(np.linspace(az - ap / 2, az + ap / 2, 721))
    ang += [a for a in range(-360, 721, 90) if az - ap / 2 <= a <= az + ap / 2]
    ang = np.radians(np.asarray(ang))
    px = np.concatenate([gx + r * np.cos(ang) for r in (r0, r1)])
    py = np.concatenate([gy + r * np.sin(ang) for r in (r0, r1)])
    lo = np.array([px.min(), py.min()])
    hi = np.array([px.max(), py.max()])
    # cuadrado con el mismo centro y lado el mayor del rectangulo
    center, side = (lo + hi) / 2, float((hi - lo).max())
    print(f"[dataset] escalado de posicion por el sector: cuadrado de {side:.1f} m centrado en "
          f"({center[0]:.1f}, {center[1]:.1f}); rectangulo del sector "
          f"{hi[0]-lo[0]:.1f} x {hi[1]-lo[1]:.1f} m")
    return (center - side / 2).astype(np.float32), (center + side / 2).astype(np.float32)


def _cell_folds(counts, n_folds, split_seed, por_estrato, pasadas=50):
    """Reparte las celdas en n_folds pliegues equilibrados a la vez en terminales y en cada estrato.

    Cada celda es un vector x = [terminales, terminales del estrato 1, ...] y cada pliegue debe
    sumar T = total / n_folds en cada componente. El coste de un reparto es
    suma_pliegues suma_j ((L_j - T_j) / T_j)^2, con L la carga del pliegue.
      1. Voraz: las celdas de mayor a menor numero de terminales (empates al azar con split_seed),
         cada una al pliegue en que el coste sube menos.
      2. Mejora local: mover una celda a otro pliegue o intercambiar dos de pliegues distintos si baja
         el coste, hasta que una pasada no mejora o `pasadas`.
    Es determinista con split_seed."""
    X = np.column_stack([counts, por_estrato]).astype(np.float64)        # (C, 1 + k)
    T = X.sum(0) / n_folds
    T[T == 0] = 1.0                                                        # estrato vacio
    rng = np.random.default_rng(split_seed)
    order = rng.permutation(len(counts))
    order = order[np.argsort(-counts[order], kind="stable")]
    fold_of = np.empty(len(counts), np.int64)
    L = np.zeros((n_folds, X.shape[1]))
    coste = lambda carga: float((((carga - T) / T) ** 2).sum())
    # 1. voraz
    for c in order:
        k = int(np.argmin([(((L[f] + X[c] - T) / T) ** 2).sum() - (((L[f] - T) / T) ** 2).sum()
                           for f in range(n_folds)]))
        fold_of[c] = k
        L[k] += X[c]
    # 2. mejora local con movimientos e intercambios
    for _ in range(pasadas):
        mejora = False
        for c in order:
            p = fold_of[c]
            for q in range(n_folds):
                if q == p:
                    continue
                d = coste(np.stack([L[p] - X[c], L[q] + X[c]])) - coste(L[[p, q]])
                if d < -1e-12:
                    L[p] -= X[c]; L[q] += X[c]; fold_of[c] = q; p = q; mejora = True
        for a in order:
            for b in order:
                p, q = fold_of[a], fold_of[b]
                if p == q:
                    continue
                Lp, Lq = L[p] - X[a] + X[b], L[q] - X[b] + X[a]
                d = coste(np.stack([Lp, Lq])) - coste(L[[p, q]])
                if d < -1e-12:
                    L[p], L[q] = Lp, Lq; fold_of[a], fold_of[b] = q, p; mejora = True
        if not mejora:
            break
    return fold_of


def _min_dist(points, ref, chunk=500):
    """Distancia de cada punto al mas cercano de `ref`: con el arbol k-d de scipy si esta y, si no,
    por fuerza bruta en tramos."""
    try:
        from scipy.spatial import cKDTree
        return cKDTree(ref).query(points)[0]
    except ImportError:
        pass
    out = np.empty(len(points))
    for i in range(0, len(points), chunk):
        p = points[i:i + chunk]
        dist = np.sqrt(((p[:, None, :] - ref[None, :, :]) ** 2).sum(-1))
        out[i:i + chunk] = dist.min(1)
    return out


def denorm_xy(xy_norm, xy_min, xy_max, pos_norm=(0.0, 1.0)):
    """Coordenadas normalizadas -> metros."""
    lo, hi = pos_norm
    t = (np.asarray(xy_norm) - lo) / (hi - lo)
    return t * (np.asarray(xy_max) - np.asarray(xy_min)) + np.asarray(xy_min)
