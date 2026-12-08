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
