"""Lanzador de los experimentos del capitulo 5: la orden de cada resultado.

Desde src/:
    python experimentos.py --lista
    python experimentos.py modelo_final peso_10 ...

Cada nombre de la tabla `TABLA` entrena con train.py y evalua con exp/evalua_pliegue.py, evalua un
modelo ya entrenado, lanza los comparadores clasicos de classical_loc.py o ejecuta un analisis de exp/
sobre resultados ya calculados. Las salidas quedan en results/<nombre>.pt (pesos),
results/<nombre>.json (historial y prueba de train.py) y results/<nombre>_<particion>.json/.npz
(evalua_pliegue); los analisis escriben results/<nombre>.json. Lo que un experimento necesita de otro
(`requiere`) se lanza antes si no esta terminado.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
SALIDA = "results"
DATOS = "data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue"
# los 200 000 primeros terminales del conjunto de 400 000 (sus 400 primeros shards), los de la
# multiestacion y la comparacion con Multi-RTT
DATOS_200K = "data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_200000ue_de400k"
# los 92 504 terminales de la primera parte trazada, con sus 128 elementos de antena en bruto y con
# los 32 puertos virtualizados (las 92 504 primeras filas del conjunto de 400 000)
PARTE_128 = "data/rt_munich_128ant_dualpol_3gnb_273t_pil_92500ue"
DATOS_92K_128 = "data/rt_munich_128ant_dualpol_3gnb_273t_pil_92504ue_de400k"
DATOS_92K_32 = "data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_92504ue_de400k"
N_92K = 92504

# el modelo final es train.py sin opciones; la version anterior reparte el esfuerzo entre las dos
# perdidas con varianzas aprendidas (Kendall et al.) y usa la log-magnitud sin cuantizar
ANTERIOR = ["--reparto", "incertidumbre", "--peso_loc", "1", "--mag_rsrp_db", "none"]
# los puntos de 32 y 64 bits se entrenaron con la magnitud cuantizada como el L1-RSRP
ANTERIOR_CUANTIZADA = ["--reparto", "incertidumbre", "--peso_loc", "1"]
# 16 puertos de una polarizacion y un receptor, 256 bits, 28 000 terminales, solo validacion
UNIPOL = ["--encoded_dim", "128", "--code_bits", "2", "--n_train", "28000", "--epochs", "110",
          "--sin_prueba"]


def enlaza(origen, destino):
    """Enlace duro de un shard; si el sistema de ficheros no lo admite, copia."""
    try:
        os.link(origen, destino)
    except OSError:
        shutil.copy2(origen, destino)


def prepara_200k():
    """Crea el conjunto de 200 000 terminales con enlaces a los 400 primeros shards del de 400 000
    y un meta.json con su numero de terminales."""
    destino, origen = os.path.join(AQUI, DATOS_200K), os.path.join(AQUI, DATOS)
    if os.path.isdir(destino):
        return
    os.makedirs(destino)
    for k in range(400):
        f = f"shard_{k:05d}.npz"
        enlaza(os.path.join(origen, f), os.path.join(destino, f))
    with open(os.path.join(origen, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    meta["n_kept"] = 200000
    with open(os.path.join(destino, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def prepara_puertos():
    """Crea los dos conjuntos de 92 504 terminales con enlaces a los shards ya generados. El de 128
    elementos usa la primera parte trazada con el meta.json de la parte, n_pol 2 y la escala de
    posicion del conjunto de 400 000; el de 32 puertos, las 92 504 primeras filas de ese conjunto."""
    d128, d32, origen = (os.path.join(AQUI, d) for d in (DATOS_92K_128, DATOS_92K_32, DATOS))
    with open(os.path.join(origen, "meta.json"), encoding="utf-8") as f:
        meta400 = json.load(f)
    if not os.path.isdir(d128):
        parte = os.path.join(AQUI, PARTE_128)
        os.makedirs(d128)
        for f in sorted(x for x in os.listdir(parte) if x.endswith(".npz")):
            enlaza(os.path.join(parte, f), os.path.join(d128, f))
        with open(os.path.join(parte, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        meta.update(n_pol=2, n_kept=N_92K, xy_min=meta400["xy_min"], xy_max=meta400["xy_max"])
        with open(os.path.join(d128, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    if not os.path.isdir(d32):
        import numpy as np
        os.makedirs(d32)
        llenos, resto = divmod(N_92K, 500)
        for k in range(llenos):
            enlaza(os.path.join(origen, f"shard_{k:05d}.npz"), os.path.join(d32, f"shard_{k:05d}.npz"))
        z = np.load(os.path.join(origen, f"shard_{llenos:05d}.npz"))
        np.savez_compressed(os.path.join(d32, f"shard_{llenos:05d}.npz"), **{k: z[k][:resto] for k in z.files})
        with open(os.path.join(d32, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(dict(meta400, n_kept=N_92K), f, indent=2)


# evaluaciones de evalua_pliegue: (sufijo, particion, opciones)
TEST = ("test", "test", [])                                    # tasa K = 4, 6 y eType-II
TEST_TASA = ("test", "test", ["--K", "4", "--rate_snr", "20", "--sin_etype2"])   # solo K = 4 a 20 dB, sin eType-II
TEST_SIN_TASA = ("test", "test", ["--n_tasa", "0"])            # solo posicion y NMSE
VAL_SIN_TASA = ("val", "val", ["--n_tasa", "0"])               # la validacion fija el factor de sigma
VAL_TASA = ("val", "val", ["--K", "4", "--rate_snr", "20", "--sin_etype2"])   # K = 4 a 20 dB en validacion


def _tipo2(comb):
    """Evaluacion en la prueba con la combinacion de parametros `comb` del eType-II."""
    return ("test", "test", ["--r16_param_comb", str(comb)])


TABLA = {}


def _entrena(nombre, apartado, opciones, evalua=(), requiere=None, descripcion="", prepara=None):
    TABLA[nombre] = dict(tipo="entrena", apartado=apartado, opciones=opciones, evalua=list(evalua),
                         requiere=[requiere] if requiere else [], descripcion=descripcion, prepara=prepara)


def _evalua(nombre, apartado, modelo, opciones, descripcion=""):
    TABLA[nombre] = dict(tipo="evalua", apartado=apartado, modelo=modelo, evalua=[("test", "test", opciones)],
                         requiere=[modelo], descripcion=descripcion)


def _analisis(nombre, apartado, requiere, orden, salida, descripcion=""):
    """Script de exp/ sobre resultados ya calculados; `salida` es el fichero que escribe."""
    TABLA[nombre] = dict(tipo="analisis", apartado=apartado, requiere=requiere, orden=orden, salida=salida,
                         descripcion=descripcion)


# ---- modelo final y sus pliegues
_entrena("modelo_final", "5.1.2, 5.2.1, 5.2.2, 5.3.1, 5.4.4, 5.6.6", [],
         [TEST, VAL_SIN_TASA], descripcion="geografica, pliegue 0, peso 100 de la posicion")
for k in range(1, 5):
    _entrena(f"pliegue_geografico_{k}", "5.5.4", ["--fold", str(k)], descripcion=f"modelo final, geografica, pliegue {k}")
for k in range(5):
    _entrena(f"pliegue_aleatorio_{k}", "5.5.4", ["--split_mode", "random", "--fold", str(k)],
             descripcion=f"modelo final, aleatoria, pliegue {k}")
for k in range(5):
    _entrena(f"anterior_geografico_{k}", "5.2.2, 5.3.1, 5.5.3, 5.5.4",
             ANTERIOR + ["--fold", str(k)], [TEST], descripcion=f"version anterior, geografica, pliegue {k}")
    _entrena(f"anterior_aleatorio_{k}", "5.5.4", ANTERIOR + ["--split_mode", "random", "--fold", str(k)],
             [TEST], descripcion=f"version anterior, aleatoria, pliegue {k}")

# ---- peso de la posicion: el peso 100 es el modelo final; las curvas se leen en la epoca 30 del
# historial de la validacion
for w in (10, 1000, 10000, 100000, 1000000):
    _entrena(f"peso_{w}", "5.4.1", ["--peso_loc", str(float(w))],
             descripcion=f"peso {w} de la posicion; la figura usa la epoca 30 del historial")
_entrena("sin_media_movil", "5.1.2", ["--ema_decay", "0"], descripcion="modelo final sin media movil de los pesos")

# ---- semillas
for s in range(1, 5):
    _entrena(f"semilla_{s}", "5.6.1, 5.6.6", ["--seed", str(s)], [TEST_SIN_TASA, VAL_SIN_TASA],
             descripcion=f"modelo final con la semilla {s} (la 42 es modelo_final)")

# ---- bits del informe
_entrena("bits_1024", "5.2.3, 5.4.3", ["--encoded_dim", "512"], [TEST_TASA], descripcion="1024 bits, modelo final")
_entrena("bits_1396", "5.4.3", ["--encoded_dim", "698"], descripcion="1396 bits, modelo final")
_entrena("bits_anterior_32", "5.4.3", ANTERIOR_CUANTIZADA + ["--encoded_dim", "16"], [TEST_TASA], descripcion="32 bits, version anterior")
_entrena("bits_anterior_64", "5.4.3", ANTERIOR_CUANTIZADA + ["--encoded_dim", "32"], [TEST_TASA], descripcion="64 bits, version anterior")
# 349 numeros de 2 bits dan 698 bits (el punto de 698 es anterior_geografico_0); la combinacion de
# parametros del eType-II con que se compara cada presupuesto es la de TS 38.214, tabla 5.2.2.2.5-1
for bits_tipo2, numeros, comb in ((137, 68, 1), (253, 126, 3), (393, 196, 4), (533, 266, 5)):
    _entrena(f"bits_anterior_{bits_tipo2}", "5.2.3, 5.4.3", ANTERIOR + ["--encoded_dim", str(numeros)],
             [_tipo2(comb)], descripcion=f"{2 * numeros} bits frente al eType-II de {bits_tipo2} bits")

# ---- juntas, por separado y en secuencia
_entrena("solo_reconstruccion", "5.4.2", ANTERIOR + ["--task", "recon"], [TEST], descripcion="solo reconstruye")
_entrena("solo_posicion", "5.4.2", ANTERIOR + ["--task", "loc"], [TEST], descripcion="solo localiza (version anterior)")
_entrena("secuencial", "5.4.2",
         ["--loc_desde", "canal", "--pesos_iniciales", f"{SALIDA}/solo_reconstruccion.pt",
          "--pesos_parte", "autocodificador", "--congela_codificador", "--warmup_epochs", "0"],
         [TEST_TASA], requiere="solo_reconstruccion",
         descripcion="cabeza de posicion sobre el canal reconstruido, autocodificador congelado")
_entrena("tres_pasos", "5.4.2", ["--training_schedule", "staged"], [TEST_TASA],
         descripcion="reconstruccion, cabeza con el codificador congelado y ajuste conjunto")

# ---- cantidad de datos: 60 epocas, alargadas a 115 y 231 con 27 000 y 13 500 terminales
for modo, etiqueta in (("geografico", []), ("aleatorio", ["--split_mode", "random"])):
    for n, epocas in ((13500, 231), (27000, 115), (54000, 60), (108772, 60), ("todos", 60)):
        extra = [] if n == "todos" else ["--n_train", str(n)]
        _entrena(f"datos_{modo}_{n}", "5.5.5", ANTERIOR + etiqueta + extra + ["--epochs", str(epocas)],
                 descripcion=f"version anterior, {modo}, {n} terminales de entrenamiento, {epocas} epocas")

# ---- sin el tope de 32 puertos: los 32 puertos y los 128 elementos de antena sobre los mismos
# terminales (los que la estacion 0 alcanza en los dos conjuntos), 60 epocas, validacion
for nombre, datos, otro, texto in (("32", DATOS_92K_32, DATOS_92K_128, "32 puertos virtualizados"),
                                   ("128", DATOS_92K_128, DATOS_92K_32, "128 elementos de antena como puertos")):
    _entrena(f"tope_puertos_{nombre}", "5.2.5",
             ANTERIOR + ["--epochs", "60", "--sin_prueba", "--data_dir", datos, "--conserva_de", otro],
             [VAL_TASA], descripcion=f"version anterior, {texto}, 92 504 terminales", prepara=prepara_puertos)

# ---- cambio de simulador (validacion); los conjuntos se generan con gen_sionna.py, gen_deepmimo.py y gen_cdl.py
_DM = "data/dm_asu_campus_3p5_V16p_273t_pil_54720ue"
_MU = "data/rt_munich_V16p_273t_pil_50000ue_de32p_exteriores"
for nombre, datos, particion in (("munich", _MU, "geographic"), ("asu", _DM, "geographic")):
    for sufijo, tarea in (("reconstruccion", "recon"), ("posicion", "joint")):
        _entrena(f"simulador_{nombre}_{sufijo}", "5.5.6",
                 ANTERIOR + UNIPOL + ["--data_dir", datos, "--task", tarea, "--split_mode", particion],
                 descripcion=f"version anterior, {nombre}, 16 puertos, {sufijo}")
_entrena("simulador_cdl_b_reconstruccion", "5.5.6",
         ANTERIOR + UNIPOL + ["--data_dir", "data/cdl_B_V16p_273t_pil_50000", "--task", "recon",
                              "--split_mode", "random"],
         descripcion="version anterior, CDL-B, 16 puertos, reconstruccion")

# ---- multiestacion: los 200 000 primeros terminales; la prueba da el error y los bits medios del
# informe, y results/<nombre>_posiciones.npz la posicion de cada terminal de prueba
for nombre, estaciones, particion in (("geografica_1", 1, []), ("geografica_3", 3, []),
                                      ("aleatoria_3", 3, ["--split_mode", "random"])):
    TABLA[f"multiestacion_{nombre}"] = dict(
        tipo="multiestacion", apartado="5.3.2", requiere=[], evalua=[],
        opciones=ANTERIOR + ["--data_dir", DATOS_200K, "--n_gnb", str(estaciones)] + particion,
        descripcion=f"version anterior, {estaciones} estacion(es), terminales alcanzados por la 0")

# ---- robustez: entrenamientos
_entrena("temporizacion_margen_4", "5.6.4", ["--precola", "4"], descripcion="ventana con 4 taps antes de la primera llegada")
_entrena("temporizacion_10ns_margen_4", "5.6.4", ["--precola", "4", "--error_temporizacion_ns", "10"],
         descripcion="error de temporizacion T1 = 10 ns en entrenamiento y prueba, con margen de 4 taps")
_entrena("temporizacion_10ns", "5.6.4", ["--error_temporizacion_ns", "10"],
         descripcion="error de temporizacion T1 = 10 ns, sin margen")
_entrena("etiquetas_3m", "5.6.5", ["--ruido_etiquetas_m", "3"],
         descripcion="ruido de 3 m por eje en las posiciones de entrenamiento y validacion")

# ---- robustez: evaluaciones del modelo final sin reentrenar
for db in (20, 25, 30, 45):
    _evalua(f"estimacion_{db}db", "5.6.2", "modelo_final", ["--est_snr_db", str(db)],
            f"estimacion del canal a {db} dB en la prueba")
    _evalua(f"anterior_estimacion_{db}db", "5.6.2", "anterior_geografico_0", ["--est_snr_db", str(db)],
            f"version anterior, estimacion del canal a {db} dB")
for p in ("0.001", "0.01", "0.05"):
    _evalua(f"errores_bit_{p}", "5.6.3", "modelo_final", ["--errores_bit", p, "--sin_etype2"],
            f"fraccion {p} de bits del informe cambiados")
for nombre, db in (("mas", 3), ("menos", -3)):
    _evalua(f"potencia_{nombre}_3db", "5.6.3", "modelo_final", ["--desfase_potencia_db", str(db), "--sin_etype2"],
            f"{db:+d} dB en la magnitud que lee la cabeza")
_evalua("temporizacion_retraso_1_tap", "5.6.4", "modelo_final", ["--desplaza_taps", "1", "--sin_etype2"],
        "la entrada se retrasa un tap")
_evalua("temporizacion_adelanto_1_tap", "5.6.4", "modelo_final", ["--desplaza_taps", "-1", "--sin_etype2"],
        "la entrada se adelanta un tap")

# ---- comparadores clasicos de posicion (E-CID y Multi-RTT, con 2 y 10 ns de error de reloj)
TABLA["clasico_una_estacion"] = dict(
    tipo="clasico", apartado="5.1.3, 5.3.1", requiere=[], evalua=[],
    opciones=["--data_dir", DATOS, "--max_gnb", "1"], descripcion="E-CID con la estacion de servicio")
TABLA["clasico_tres_estaciones"] = dict(
    tipo="clasico", apartado="5.1.3, 5.3.2", requiere=[], evalua=[],
    opciones=["--data_dir", DATOS_200K, "--max_gnb", "3"], descripcion="Multi-RTT con las 3 estaciones")

# ---- analisis sobre los resultados anteriores
_analisis("incertidumbre", "5.6.6", ["modelo_final"] + [f"semilla_{s}" for s in range(1, 5)],
          ["exp/calibra_sigma.py", "--resultados", SALIDA, "--out", f"{SALIDA}/incertidumbre.json"],
          f"{SALIDA}/incertidumbre.json", "calibracion de sigma con el factor de la validacion, un modelo y 5 semillas")
_analisis("etype2_fuera_norma", "5.2.3, 5.4.3", ["modelo_final"],
          ["exp/etype2_fuera_norma.py", "--evaluacion", f"{SALIDA}/modelo_final_test.npz", "--out",
           f"{SALIDA}/etype2_fuera_norma.json"],
          f"{SALIDA}/etype2_fuera_norma.json", "eType-II de rango 2 por encima del techo de la norma y sin cuantizar")
for k in range(5):
    _analisis(f"distancia_entrenamiento_{k}", "5.5.3", [f"anterior_geografico_{k}"],
              ["exp/distancia_entrenamiento.py", "--evaluacion", f"{SALIDA}/anterior_geografico_{k}_test.npz",
               "--out", f"{SALIDA}/distancia_entrenamiento_{k}.json"],
              f"{SALIDA}/distancia_entrenamiento_{k}.json",
              f"version anterior, pliegue geografico {k}: error frente a la distancia al entrenamiento")


def lanza(orden):
    """Ejecuta una orden desde src/ y para si falla."""
    print("+ " + " ".join(orden), flush=True)
    if subprocess.run(orden, cwd=AQUI).returncode:
        sys.exit(f"fallo: {' '.join(orden)}")


def entrena(nombre, e):
    """train.py con las opciones de la entrada, y las evaluaciones de evalua_pliegue."""
    base = f"{SALIDA}/{nombre}"
    if e["prepara"]:
        e["prepara"]()
    lanza([sys.executable, "-u", "train.py", *e["opciones"], "--save_path", base + ".pt",
           "--history_out", base + ".json"])
    evalua(nombre, e)


def evalua(nombre, e):
    """evalua_pliegue sobre el punto de control, una vez por evaluacion de la entrada."""
    modelo = e.get("modelo", nombre)
    for sufijo, particion, opciones in e["evalua"]:
        salida = f"{SALIDA}/{nombre}_{sufijo}"
        lanza([sys.executable, "-u", "exp/evalua_pliegue.py", "--ckpt", f"{SALIDA}/{modelo}.pt",
               "--particion", particion, *opciones, "--out", salida])


def multiestacion(nombre, e):
    """Entrena el modelo de varias estaciones y guarda la posicion de cada terminal de prueba."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    import train as T
    from losses import escala_sigma_de
    from options import kw_de_args, parser
    from splits import denorm_xy

    prepara_200k()
    base = f"{SALIDA}/{nombre}"
    args = parser().parse_args(e["opciones"] + ["--save_path", base + ".pt", "--history_out", base + ".json"])
    kw = kw_de_args(args)
    res = T.train_multitask(**kw)
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump({"argv": sys.argv, "args": vars(args), "history": res["history"], "best": res["best"],
                   "best_rec": res.get("best_rec"), "test_rec": res.get("test_rec"), "test": res["test"],
                   "tamanos": dict(zip(("entrenamiento", "validacion", "prueba"),
                                       (len(x) for x in res["feeds"])))}, f, indent=1)
    net, te = res["net"], res["feeds"][2]
    dev = next(net.parameters()).device
    lo, hi = te.pos_norm
    metros = (np.asarray(te.xy_max) - np.asarray(te.xy_min)) / (hi - lo)
    esc = escala_sigma_de(kw["loc_loss"])
    pred, real, sigma = [], [], []
    net.eval()
    with torch.no_grad():
        for lote in DataLoader(te, batch_size=64):
            ch, xy, mag, mask, _ = T._lote(lote, te, dev, kw["use_magnitude"])
            o = T._pasa(net, ch, mag, mask)
            pred.append(denorm_xy(o["xy"].cpu().numpy(), te.xy_min, te.xy_max, te.pos_norm))
            real.append(denorm_xy(xy.cpu().numpy(), te.xy_min, te.xy_max, te.pos_norm))
            lv = o["xy_logvar"].clamp(-20.0, 20.0).cpu().numpy()
            sigma.append(np.sqrt(((esc * np.exp(0.5 * lv) * metros) ** 2).sum(axis=1)))
    np.savez(base + "_posiciones.npz", xy_pred=np.concatenate(pred).astype(np.float32),
             xy_true=np.concatenate(real).astype(np.float32), xy_sigma=np.concatenate(sigma).astype(np.float32),
             idx_prueba=te.raw_index[te.indices].astype(np.int64))


def clasico(nombre, e):
    """classical_loc.py: E-CID y Multi-RTT sobre los terminales de prueba de la red."""
    if "200000ue" in " ".join(e["opciones"]):
        prepara_200k()
    base = f"{SALIDA}/{nombre}"
    lanza([sys.executable, "-u", "classical_loc.py", *e["opciones"], "--out", base + ".json",
           "--por_terminal", base + ".npz"])


def analisis(nombre, e):
    """Script de exp/ sobre los resultados de lo que requiere."""
    lanza([sys.executable, "-u", *e["orden"]])


def terminado(nombre):
    """Si ya existen los ficheros que produce `nombre`."""
    e = TABLA[nombre]
    base = os.path.join(AQUI, SALIDA, nombre)
    if e["tipo"] == "analisis":
        ficheros = [os.path.join(AQUI, e["salida"])]
    elif e["tipo"] == "multiestacion":
        ficheros = [base + "_posiciones.npz"]
    elif e["tipo"] == "clasico":
        ficheros = [base + ".npz"]
    else:
        ficheros = [f"{base}_{sufijo}.json" for sufijo, _, _ in e["evalua"]]
        if e["tipo"] == "entrena":
            ficheros.append(base + ".json")
    return all(os.path.exists(f) for f in ficheros)


def ejecuta(nombre, hechos):
    """Lanza `nombre`, tras lo que requiere si aun no esta terminado."""
    if nombre in hechos:
        return
    e = TABLA[nombre]
    for previo in e["requiere"]:
        if not terminado(previo):
            ejecuta(previo, hechos)
    os.makedirs(os.path.join(AQUI, SALIDA), exist_ok=True)
    {"entrena": entrena, "evalua": evalua, "multiestacion": multiestacion, "clasico": clasico,
     "analisis": analisis}[e["tipo"]](nombre, e)
    hechos.add(nombre)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("nombres", nargs="*", help="experimentos de la tabla")
    ap.add_argument("--lista", action="store_true", help="muestra la tabla y sale")
    args = ap.parse_args()
    if args.lista or not args.nombres:
        for nombre, e in TABLA.items():
            print(f"{nombre:36s} {e['tipo']:14s} {e['apartado']:22s} {e['descripcion']}")
        return
    desconocidos = [n for n in args.nombres if n not in TABLA]
    if desconocidos:
        sys.exit(f"no estan en la tabla: {', '.join(desconocidos)} (python experimentos.py --lista)")
    hechos = set()
    for nombre in args.nombres:
        ejecuta(nombre, hechos)


if __name__ == "__main__":
    main()
