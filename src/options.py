"""Linea de ordenes del entrenamiento (parser de train.py), su paso a los argumentos de
train_multitask y la carpeta de la cache del alimentador. Solo usa argparse y os: se importa sin
cargar torch."""

import argparse
import os


def _ninguno(tipo):
    """Conversor de argparse que acepta 'none' (o 0 con los enteros) como None."""
    def conv(s):
        if str(s).lower() == "none":
            return None
        v = tipo(s)
        return None if (tipo is int and v == 0) else v
    return conv


def _entero_o_ninguno(s):
    """Conversor de argparse: un entero o 'none'."""
    return None if str(s).lower() == "none" else int(s)


def parser():
    """Linea de ordenes de train_multitask. Los valores por defecto son los del modelo final.
    Los nombres coinciden con los argumentos de train_multitask, salvo los que convierte
    `kw_de_args`."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--n_gnb", type=_ninguno(int), default=None,
                    help="estaciones del conjunto multiestacion que se usan (MultiAnchorAE); sin "
                         "el, una estacion (MultiTaskAE): la del conjunto o, con uno de varias, la 0")
    ap.add_argument("--encoded_dim", type=int, default=349, help="elementos del codeword")
    ap.add_argument("--code_bits", type=_ninguno(int), default=2,
                    help="bits por elemento del codeword; 0 o none = codeword continuo")
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--warmup_epochs", type=int, default=5,
                    help="epocas iniciales de solo reconstruccion (task joint, schedule joint)")
    ap.add_argument("--lr", type=float, default=0.001850809223164088)
    ap.add_argument("--beta1", type=float, default=0.7530358955080361, help="beta1 de AdamW")
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--ema_decay", type=float, default=0.999,
                    help="media movil exponencial de los pesos; 0 la desactiva")
    ap.add_argument("--n_refine_nets", type=int, default=5)
    ap.add_argument("--task", default="joint", choices=["joint", "recon", "loc"])
    ap.add_argument("--training_schedule", default="joint", choices=["joint", "staged", "staged_pos"],
                    help="joint = un paso (calentamiento y reparto entre tareas); staged = los tres "
                         "pasos de FLnet (reconstruccion, cabeza sobre el codificador congelado, "
                         "ajuste conjunto con tasa baja); staged_pos = el orden de FPNet (posicion, "
                         "decodificador sobre el codificador congelado, ajuste)")
    ap.add_argument("--staged_splits", type=float, nargs=3, default=[0.4, 0.2, 0.4],
                    help="staged: fraccion de epocas de los tres pasos")
    ap.add_argument("--staged_ft_lr_factor", type=float, default=0.1,
                    help="staged: tasa del ajuste conjunto = lr * este factor")
    ap.add_argument("--reparto", default="fijo", choices=["incertidumbre", "fijo"],
                    help="combinacion de las dos perdidas: fijo (L_rec + peso_loc L_loc) o "
                         "incertidumbre (log-varianzas aprendidas)")
    ap.add_argument("--peso_loc", type=float, default=100.0, help="peso de la posicion con --reparto fijo")
    ap.add_argument("--lr_reparto", type=_ninguno(float), default=0.001,
                    help="tasa propia de las log-varianzas del reparto por incertidumbre; none = la de la red")
    ap.add_argument("--loc_desde", default="codeword", choices=["codeword", "canal"],
                    help="la cabeza de posicion lee el codeword o el canal reconstruido (secuencial de FLnet)")
    ap.add_argument("--no_magnitude", action="store_true", help="la cabeza de posicion no recibe la log-magnitud")
    ap.add_argument("--mag_rsrp_db", type=_ninguno(float), default=1.0,
                    help="paso (dB) de la log-magnitud cuantizada como el L1-RSRP (7 bits, TS 38.214 "
                         "cl. 5.2.1.4.3); none = continua")
    ap.add_argument("--no_angular_dft", action="store_true")
    ap.add_argument("--csi_repr", default="explicit",
                    choices=["explicit", "precoding", "precoding_subband"],
                    help="objetivo de la realimentacion (TR 38.843 cl. 7.1.2): canal explicito en "
                         "angulo-retardo, matriz de precodificacion en angulo-retardo o por subbanda")
    ap.add_argument("--sb_R", type=int, default=2, choices=[1, 2],
                    help="con precoding_subband: unidades de frecuencia del eType-II, N3 = 18 (1) o 35 (2)")
    ap.add_argument("--split_mode", default="geographic", choices=["random", "geographic"],
                    help="random = permutacion por terminal; geographic = por celdas con banda de guarda")
    ap.add_argument("--split_block_m", type=float, default=25.0, help="geographic: lado de la celda (m)")
    ap.add_argument("--split_margin_m", type=float, default=5.0, help="geographic: banda de guarda (m)")
    ap.add_argument("--fold", type=_entero_o_ninguno, default=0,
                    help="pliegue de prueba de la validacion cruzada geografica (0..n_folds-1); "
                         "none = un sorteo unico")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--split_seed", type=int, default=0, help="semilla de la particion")
    ap.add_argument("--split_filas_ref", type=_ninguno(int), default=200000,
                    help="geographic: el reparto de celdas sale de los terminales de estas primeras "
                         "filas del conjunto; none = de todos")
    ap.add_argument("--conserva_de", default=None,
                    help="otro conjunto con las mismas filas: solo se conservan los terminales que la "
                         "estacion 0 alcanza en los dos (misma particion para entradas distintas del "
                         "mismo terminal)")
    ap.add_argument("--n_train", type=int, default=None,
                    help="subconjunto de entrenamiento de este tamano; validacion y prueba fijas")
    ap.add_argument("--subset_seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42, help="semilla del modelo (inicializacion, lotes, ruido)")
    ap.add_argument("--est_snr_db", type=_ninguno(float), default=35.5,
                    help="ruido de estimacion de canal (dB por RE del terminal mediano); none = canal ideal")
    ap.add_argument("--n_taps", type=_ninguno(int), default=64,
                    help="taps que se conservan al cargar; 0 o none = todos los guardados")
    ap.add_argument("--precola", type=int, default=0,
                    help="la ventana empieza estos taps antes del 0")
    ap.add_argument("--error_temporizacion_ns", type=float, default=0.0,
                    help="T1 (ns) del error de temporizacion del terminal (gaussiana truncada a "
                         "+-2 T1, TR 38.857), sorteado en cada lote y en validacion y prueba; 0 = sin error")
    ap.add_argument("--ruido_etiquetas_m", type=float, default=0.0,
                    help="desviacion tipica por eje (m) del ruido fijo en las posiciones de "
                         "entrenamiento y validacion; 0 = sin ruido")
    ap.add_argument("--pesos_iniciales", default=None,
                    help="punto de control cuyos pesos se cargan al empezar")
    ap.add_argument("--pesos_parte", default="todo", choices=["todo", "codificador", "autocodificador"],
                    help="que se carga de --pesos_iniciales: la red entera, solo el codificador, o el "
                         "autocodificador (la cabeza desde cero)")
    ap.add_argument("--congela_codificador", action="store_true",
                    help="el codificador queda fijo (pesos y BatchNorm); con --pesos_parte "
                         "autocodificador, tambien el decodificador")
    ap.add_argument("--sin_prueba", action="store_true", help="no evalua la particion de prueba")
    ap.add_argument("--cache_alimentador", default="auto",
                    help="cache de las particiones procesadas: auto (data/_cache_alimentador junto "
                         "al conjunto), none (sin cache) o una ruta")
    ap.add_argument("--no_determinista", action="store_true",
                    help="permite algoritmos no deterministas (mas rapido, pero la misma semilla "
                         "ya no repite el entrenamiento)")
    ap.add_argument("--save_path", default=None)
    ap.add_argument("--history_out", default=None,
                    help="JSON con la orden, los argumentos, el historial por epoca, los mejores "
                         "puntos y la prueba")
    return ap


def dir_cache_alimentador(data_dir, cache_alimentador="auto"):
    """Directorio de la cache del alimentador: "auto", la carpeta _cache_alimentador junto al
    conjunto; None o "none", sin cache; si no, la ruta dada."""
    if cache_alimentador is None or str(cache_alimentador).lower() == "none":
        return None
    if str(cache_alimentador).lower() == "auto":
        return os.path.join(os.path.dirname(os.path.abspath(data_dir)), "_cache_alimentador")
    return str(cache_alimentador)


def kw_de_args(args, quita=()):
    """De la linea de ordenes a los argumentos de train_multitask: mismos nombres, salvo los
    que se convierten; `quita` son las opciones propias de quien amplie el parser."""
    kw = dict(vars(args))
    for k in ("history_out",) + tuple(quita):
        kw.pop(k)
    kw["use_magnitude"] = not kw.pop("no_magnitude")
    kw["angular_dft"] = not kw.pop("no_angular_dft")
    kw["deterministic"] = not kw.pop("no_determinista")
    kw["staged_splits"] = tuple(kw["staged_splits"])
    return kw
