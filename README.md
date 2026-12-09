# CSI-ISAC

Código del trabajo de fin de grado *Compresión de CSI con posicionamiento integrado en 5G FDD mediante
IA/ML* (Universidad de Sevilla).

Un autoencoder basado en CsiNet+ comprime el canal de bajada que mide el terminal en un informe
de CSI con el mismo número de bits que el libro de códigos de tipo II mejorado (Release 16). De la
misma palabra código, una cabeza de localización da la posición del terminal y su incertidumbre.
Los canales se generan por trazado de rayos con Sionna RT sobre la escena de Múnich, con tres
estaciones de 32 puertos y terminales de dos puertos, en la rejilla de CSI-RS de 273 bloques de
recurso a 3,5 GHz.

## Estructura de `src/`

| Fichero | Contenido |
|---|---|
| `gen_sionna.py`, `tracing.py` | Generación de los canales con Sionna RT |
| `ports.py`, `virtualization.py` | Paso de 128 antenas a 32 puertos y a una polarización |
| `gen_deepmimo.py`, `gen_cdl.py`, `canal_rayos.py` | Canales de otros simuladores (DeepMIMO y CDL de 3GPP) |
| `processing.py` | Construcción de las entradas de entrenamiento, validación y prueba |
| `loading.py`, `estimation.py`, `representation.py`, `splits.py` | Carga, estimación del canal sobre la CSI-RS, representación y particiones |
| `csinet.py`, `model.py`, `model_multignb.py` | Codificador y decodificador, cabeza de localización y modelo multiestación |
| `losses.py`, `options.py`, `train.py` | Pérdidas, línea de órdenes y entrenamiento |
| `evaluation.py`, `baselines.py` | SGCS, tasa con precodificación RZF y libro de códigos eType-II |
| `classical_loc.py` | Comparadores de posición, E-CID y Multi-RTT |
| `exp/evalua_pliegue.py` | Evaluación de un modelo entrenado en la partición de prueba |
| `exp/calibra_sigma.py`, `exp/etype2_fuera_norma.py`, `exp/distancia_entrenamiento.py` | Análisis de la incertidumbre declarada, del eType-II fuera de la norma y del error frente a la distancia al entrenamiento |
| `experimentos.py` | La orden de cada resultado del capítulo de experimentos |

## Uso

Desde `src/`, en un entorno con las dependencias de `requirements.txt`:

```
python gen_sionna.py conjunto --gnb 3 --partes 92500:700 92500:800
python train.py --save_path results/modelo.pt --history_out results/modelo.json
python exp/evalua_pliegue.py --ckpt results/modelo.pt
python classical_loc.py --data_dir data/<conjunto> --out results/clasico.json
```

`train.py` sin más opciones entrena el modelo final de la memoria: 349 números de 2 bits (698
bits), peso 100 de la posición, partición geográfica (pliegue 0) y estimación del canal a 35,5 dB.
El conjunto de la memoria reúne cinco partes generadas con las semillas 700, 800, 900, 2000 y 2100,
400 000 terminales en total.

La generación necesita una GPU con soporte de OptiX para Sionna RT; `gen_cdl.py` usa Sionna 0.19
con TensorFlow, en un entorno aparte.

## Experimentos

`src/experimentos.py` reúne la orden de cada resultado del capítulo de experimentos. Desde `src/`:

```
python experimentos.py --lista
python experimentos.py modelo_final peso_10 bits_1024
```

La lista da, por nombre, el tipo de orden y el apartado del capítulo que alimenta. Cada experimento
entrena con `train.py` y evalúa con `exp/evalua_pliegue.py`, evalúa un modelo ya entrenado
(`estimacion_20db`, `errores_bit_0.01`, `temporizacion_retraso_1_tap`), lanza `classical_loc.py`
(`clasico_una_estacion`, `clasico_tres_estaciones`) o ejecuta un análisis sobre resultados ya
calculados (`incertidumbre`, `etype2_fuera_norma`, `distancia_entrenamiento_<k>`). Las salidas quedan
en `results/<nombre>.pt` y `.json` (historial y prueba de `train.py`) y en `results/<nombre>_test.json`
y `.npz` (`evalua_pliegue`); los análisis escriben `results/<nombre>.json`. Lo que un experimento
necesita de otro se lanza antes si aún no está terminado: `secuencial` parte de `solo_reconstruccion`,
las evaluaciones sin reentrenar, del modelo que evalúan, y los análisis, de los modelos que leen.

Los nombres con `anterior` son la versión anterior del modelo, con las varianzas de las dos
pérdidas aprendidas y la log-magnitud sin cuantizar. Las curvas de `peso_*` se leen en la época 30
del historial. Los experimentos `multiestacion_*` usan los 200 000 primeros terminales del conjunto
(se enlazan a sus 400 primeros shards la primera vez) y guardan además la posición de cada terminal
de prueba en `results/<nombre>_posiciones.npz`. Los `simulador_*` entrenan sobre 16 puertos de una
polarización y un receptor, con los conjuntos `data/rt_munich_V16p_273t_pil_50000ue_de32p_exteriores`
(`gen_sionna.py una_pol`), `data/dm_asu_campus_3p5_V16p_273t_pil_54720ue` (`gen_deepmimo.py`) y
`data/cdl_B_V16p_273t_pil_50000` (`gen_cdl.py`). `tope_puertos_32` y `tope_puertos_128` entrenan sobre
los mismos 92 504 terminales, con los 32 puertos virtualizados y con los 128 elementos de antena
(`train.py --conserva_de`); sus conjuntos se enlazan la primera vez a la primera parte de 128 elementos
(`data/rt_munich_128ant_dualpol_3gnb_273t_pil_92500ue`) y a las primeras filas del conjunto de 400 000.

## Figuras

```
python figuras/cap5.py --resultados src/results --salida figuras
```

Dibuja las figuras del capítulo de experimentos desde los ficheros de `src/results/` que escribe
`experimentos.py` (los nombres están en `RESULTADOS`, al principio de `figuras/cap5.py`). La figura de
la búsqueda de la tasa de aprendizaje lee `busqueda/ronda1` y `busqueda/ronda2`, que `experimentos.py`
no produce, y se omite si no están.

## Lo que este código no reproduce

Parte de los resultados de la memoria se obtuvo con la receta de entrenamiento anterior a la final, que
`train.py` ya no admite: la comparación de qué representar (apartado 5.2.4), las variantes de
arquitectura (apartado 5.1.2), el entrenamiento por separado (apartado 5.4.2) y la búsqueda de la
receta (tasa de aprendizaje y beta1).
