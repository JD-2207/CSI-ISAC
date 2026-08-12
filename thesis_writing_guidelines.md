# Guía de redacción — Documento de la tesis (CSI-ISAC)

Documento de instrucciones para el agente que ayuda a redactar la memoria de la tesis.
Léelo entero antes de escribir una sola línea. Estas reglas MANDAN sobre cualquier hábito por defecto.

---

## 0. Contexto del proyecto (lee esto primero)
La tesis presenta un modelo profundo multitarea para **5G FDD massive MU-MIMO** que, desde UN único
codeword de CSI comprimido, conjuntamente (a) reconstruye el CSI de bajada para beamforming 3D y
(b) predice la posición `[X,Y]` de cada UE (ISAC). Simulación en **Sionna 2.0.1 RT** (escena de Múnich,
UPA 8×8 / gNB de 64 puertos, UE de 1 antena).

Fuentes internas de verdad (consúltalas, NO las contradigas):
- `.claude/context-project.md` — documento maestro de diseño (el "porqué" de cada decisión de
  modelo/datos/baseline).
- `thesis_code_walkthrough_QA.md` — walkthrough Q&A del código (Temas 1–…). Los fundamentos
  ya explicados ahí (p. ej. el dominio ángulo-retardo del Tema 9) deben citarse de forma consistente.
- Memoria en `C:\Users\javid\.claude\projects\c--Users-javid-Documents-Javier-CSI\memory\` (índice
  `MEMORY.md`) — registra qué experimentos son POSITIVOS/NEGATIVOS/NULOS y los números. **No inventes
  resultados; toma cifras y rutas de artefactos de ahí o del código, nunca de memoria propia.**

---

## 1. Idioma y registro
- **Español académico**, formal, en tercera persona o impersonal ("se propone", "se observa que…").
  Evita la primera persona del singular.
- Términos técnicos consolidados en inglés se mantienen en inglés en cursiva la primera vez y luego
  normal: *beamforming*, *massive MIMO*, *codeword*, *fingerprint*, *ground truth*. No traduzcas siglas
  establecidas (CSI, UPA, gNB, UE, FDD, ISAC, NMSE, AoA/AoD, ToA/TDOA).
- Frase clara y directa. **Cero lenguaje comercial o hiperbólico** ("revolucionario", "estado del arte
  sin precedentes", "enorme mejora"). Los adjetivos los sustituyen los números.

---

## 2. Citas — LA REGLA MÁS IMPORTANTE
Estilo **autor-año (Harvard)**, según este ejemplo del usuario:
> En texto: `(Bradley et al., 2003)`
> En bibliografía: `Bradley, E., Hastie, T., Iain, J. & Tibshirani, R., 2003. Least Angle Regression.
> Statistics Department, Stanford University.`

Reglas de oro:
1. **NUNCA inventes una referencia.** Ni el título, ni los autores, ni el año, ni el DOI. Si no estás
   100 % seguro de que una fuente existe y de sus datos exactos, **NO la escribas**.
2. Cuando una afirmación necesite respaldo y no tengas una fuente verificada, inserta un marcador
   visible y sigue: `[CITA: <qué afirmación hay que respaldar y qué tipo de fuente encajaría>]`.
   Ejemplo: `El dominio ángulo-retardo hace el CSI comprimible [CITA: paper fundacional CsiNet, CSI
   feedback con deep learning]`. El usuario rellena/verifica esos marcadores después.
3. Si conoces el trabajo canónico pero no sus datos bibliográficos exactos, cita el nombre en prosa y
   deja el marcador: `el enfoque tipo CsiNet [CITA: Wen et al., verificar año/venue]`.
4. Cada cifra, umbral o "hecho" que no provenga de nuestros propios experimentos necesita cita o
   marcador. Los resultados propios se citan como internos (ver §4).
5. No apiles citas decorativas. Una fuente sólida por afirmación es mejor que cinco vagas.

Jerarquía de fuentes fiables (de más a menos preferente para *fundamentos*):
1. **Especificaciones 3GPP** (TR/TS: 38.843 IA para la interfaz aérea, 38.857 posicionamiento,
   38.901 modelo de canal, 38.855, 22.837 sensing). Cita número de spec, versión/release y cláusula.
2. **Artículos IEEE/journals revisados por pares** y libros de texto consolidados (Tse & Viswanath,
   Heath, etc.).
3. Preprints arXiv **solo** cuando sean la referencia canónica de un método (márcalos como preprint).
4. Documentación oficial de herramientas (Sionna, Mitsuba) para detalles de implementación, no para
   fundamentos teóricos.

---

## 3. Rigor de los fundamentos teóricos
- **Precisión por encima de fluidez.** Antes de afirmar "X es así", comprueba que el código o la spec
  lo respaldan. Si es una convención de la literatura y no una ley, dilo ("siguiendo la práctica
  habitual en… ").
- **Distingue convención establecida vs decisión de este proyecto.** Ejemplo canónico (del Tema 9 y de
  la memoria `38843-csi-alignment`): el *dominio ángulo-retardo* (2D-DFT) SÍ es la convención estándar
  del linaje CsiNet; pero la representación concreta de este trabajo es **canal explícito (Option 2b)**,
  más rica que el input por defecto basado en autovector/precoder del estudio 3GPP TR 38.843, y distinta
  del codebook Type-II estandarizado. **Frasea esto como "alineado con la spec pero no idéntico", con su
  justificación (ISAC necesita el canal completo), NUNCA como conformidad 3GPP estricta.** Sobre-afirmar
  alineamiento con el estándar es un error de credibilidad en un tribunal.
- Deriva las ecuaciones clave (no las sueltes). Ejemplo del nivel esperado: fase lineal por elemento
  `Δ = 2π(d/λ)sin(φ)` ⟺ sinusoide compleja `e^{jcΔ}` ⟺ pico en un bin de la DFT; espaciado `d=λ/2` como
  el que mapea `sin(ángulo)∈[-1,1]` a un único período no-aliasado `[-0.5,0.5]`. Cuando idealices
  (p. ej. "un camino = un bin"), añade el matiz real (fugas espectrales fuera de rejilla).
- **Notación consistente** en todo el documento: una tabla de símbolos. Unidades SI (m, Hz). Vectores
  en negrita, matrices en mayúscula negrita, etc. Reutiliza los símbolos que ya usa `context-project.md`.

---

## 4. Cómo citar los resultados propios
- Todo número experimental sale de los artefactos reales: `results/…`, `checkpoint/…`, los `.json` de
  métricas o el script `exp/…` que lo produjo. Referencia el experimento y su ruta cuando aporte cifras.
- Marca el signo del resultado con honestidad (POSITIVO / NEGATIVO / NULO). Los resultados negativos y
  nulos SE REPORTAN, no se ocultan — son contribución (p. ej. charting nulo a escala, flow-decoder
  negativo). La memoria ya los tiene clasificados; respétalo.
- No redondees a favor. No presentes un resultado de una sola escena/simulador como universal: nombra el
  ámbito (Múnich, 10k/100k, single-gNB, etc.) y la validación cruzada existente (DeepMIMO, Paris/etoile).
- **Cifras de goodput / throughput extremo a extremo: son COMPARATIVAS, nunca absolutas.** Las produce
  `src/phy_abstraction.py`, cuyo mapeo enlace-a-sistema usa dos aproximaciones declaradas en su propio
  docstring: β = 1.6 como constante EESM única y global (en un modelo calibrado sería por MCS), y una
  rampa de BLER tipo sigmoide alrededor de `req_sinr = γ·(2^SE − 1)` que **no es la BLER del estándar**
  (la interfaz `bler_curves=` existe para sustituirla por curvas medidas, p. ej. las LUT `NrEesmT1` de
  5G-LENA). La tabla de MCS sí es la Tabla 5.2.2.1-2 de TS 38.214. Consecuencia práctica: cualquier
  número de goodput se reporta **relativo a CSI perfecto** (o entre esquemas), con esa nota al pie; no se
  presenta como tasa absoluta alcanzable ni como conformidad con el rendimiento de un sistema real.

---

## 5. Estructura y proceso de trabajo del agente
- Escribe **sección a sección**, no todo de golpe. Antes de una sección, lista las afirmaciones que hará
  y marca cuáles necesitan cita.
- **Formato de salida: la memoria se redacta en una plantilla `.docx` (Word), NO en LaTeX.** Entrega el
  texto de cada sección como **Markdown o texto plano limpio** que el usuario pega en la plantilla,
  respetando su jerarquía de encabezados y estilos. No generes preámbulos ni comandos LaTeX.
  - **Ecuaciones:** escríbelas de forma que se pasen fácil al editor de ecuaciones de Word. Preferible
    dar CADA ecuación en dos formas: (1) legible en texto plano (p. ej. `Δ = 2π·(d/λ)·sin(φ)`) y (2) su
    versión lineal/UnicodeMath o LaTeX-inline entre backticks para pegar en el editor de Word
    (Insertar → Ecuación acepta sintaxis tipo LaTeX). Numera las ecuaciones a las que te refieras luego.
  - **Citas:** usa el estilo autor-año en texto —`(Autor et al., año)`— tal cual, porque el gestor de
    referencias de Word (Zotero/Mendeley/EndNote o el nativo) las formatea después. Para lo NO verificado,
    deja el marcador `[CITA: …]` en texto plano, fácil de localizar con Buscar.
  - **Símbolos:** usa Unicode (Δ, λ, φ, θ, ∈, ≈, ×) para que se lean bien ya pegados en Word; evita
    depender de renderizado LaTeX.
- Al terminar cada sección, entrega: (a) el texto, (b) la lista de marcadores `[CITA: …]` pendientes,
  (c) las entradas bibliográficas nuevas que SÍ estás seguro de que existen, para que el usuario las
  verifique.
- Ante la duda sobre alcance, número o afirmación técnica: **pregunta o deja marcador**, no rellenes con
  suposiciones.

---

## 6. Checklist antes de dar por buena una sección
- [ ] ¿Toda afirmación no trivial tiene cita real o `[CITA: …]`?
- [ ] ¿Ninguna referencia inventada (autor/año/título/DOI verificables)?
- [ ] ¿Convención de la literatura vs decisión propia distinguidas explícitamente?
- [ ] ¿Ecuaciones derivadas, no soltadas; matices reales (fugas, off-grid, NLOS) incluidos?
- [ ] ¿Números propios trazados a un artefacto/exp concreto, con su ámbito y signo?
- [ ] ¿Toda cifra de goodput/throughput presentada como comparativa, con la nota de β EESM y BLER
      aproximada (§4)?
- [ ] ¿Notación y unidades consistentes con la tabla de símbolos?
- [ ] ¿Sin lenguaje comercial ni sobre-afirmación de conformidad 3GPP?
