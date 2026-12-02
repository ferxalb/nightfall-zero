# **RiNA Genesis — evolución de Foundation F1**

La investigación anterior no debe descartarse. Debemos utilizarla para mejorar el diseño que ya tenemos, conservando sus fundamentos matemáticos y evitando convertir RiNA en una colección de mecanismos incompatibles.

El objetivo es desarrollar tres formas de eficiencia simultáneamente:

- **Eficiencia computacional:** procesar más tokens por segundo.
- **Eficiencia de aprendizaje:** necesitar menos tokens para alcanzar una determinada calidad.
- **Eficiencia estructural:** incrementar la capacidad neuronal sin aumentar proporcionalmente el cómputo activo.

Genesis permanece como un modelo neuronal causal, recurrente, disperso y extensible. No incorporaremos herramientas en esta etapa.

## **01. Una investigación especialmente relevante para RiNA**

He encontrado un trabajo mucho más cercano a nuestra arquitectura que los Transformers recurrentes de ByteDance.

Lin et al. · Versión revisada del 12 de noviembre de 2026

## **Allocating Recurrent Compute in Looped Language Models**

MixerLoop · arXiv:2608.18230

Esta investigación estudia específicamente dónde asignar el cómputo recurrente dentro de modelos basados en **Gated DeltaNet**, el mismo fundamento matemático utilizado por RiNA.

Propone repetir el mezclador temporal mientras ejecuta la red feed-forward una sola vez. Sus autores reportan una reducción del 43% en el cómputo de proyecciones del backbone conservando beneficios de la recurrencia en sus experimentos.

[Investigación original](https://arxiv.org/abs/2608.18230?utm_source=chatgpt.com)&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org+1

Esto abre una posibilidad que debemos investigar: **la recurrencia temporal y la recurrencia de expertos no necesariamente deben tener la misma profundidad.**

### **Foundation F1 frente a una recurrencia desacoplada**

Ambos diseños pueden reutilizar los pesos existentes. La variante derecha no reemplaza F1: constituye una ablación experimental con una semántica diferente.

En RiNA esto reduciría aproximadamente un 11,3% de los MACs analíticos actuales del forward, si se elimina una de las dos evaluaciones de expertos y se mantienen los restantes costes.

No significa que necesariamente aprenda igual de bien. El primer experto de F1 actualmente puede influir sobre la memoria temporal del segundo loop. Eliminarlo cambia ese flujo de información. Precisamente por eso debe compararse experimentalmente.

## **02. Aumentar la velocidad de entrenamiento sin modificar la arquitectura**

El perfil registrado en [`gpu_fp32_profile.json`](https://github.com/ferxalb/nightfall-zero/blob/main/research/foundation/gpu/gpu_fp32_profile.json?utm_source=chatgpt.com) revela que todavía existe un margen importante de optimización.

Rendimiento actual máximo medido

# **144.053**

tokens/s · forward + backward

GPU device-busy

# **54%**

Medido en batch 8 × 512

Memoria máxima medida

# **1,64 GiB**

De 80 GiB nominales

Objetivo exploratorio

# **700.000**

tokens/s · aún no demostrado

No estamos aprovechando suficientemente la GPU. El problema actual no es necesariamente la complejidad matemática del modelo, sino cómo ejecutamos sus operaciones.

### **2.1. Eliminar las sincronizaciones del MoE**

En `src/rina/architecture/foundation.py` actualmente tenemos:

```
for i, expert in enumerate(self.experts):    rows = ((index == i) & flat_valid).nonzero(        as_tuple=True    )[0]    if rows.numel():        values = expert(z[rows])
```

Aquí existe un problema concreto y verificable: PyTorch documenta que `torch.nonzero()` sobre CUDA provoca sincronización entre CPU y GPU.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.pytorch.org\&sz=32)

PyTorch 2.15 documentation+1

Con ocho expertos y dos loops tenemos hasta **16 invocaciones de&#x20;**`nonzero()`**&#x20;por forward**, además de las operaciones de indexación y dispersión.

La solución es utilizar un dispatch agrupado completamente residente en GPU.

PyTorch dispone actualmente de `torch.nn.functional.grouped_mm`, cuya documentación contempla FP32 y dispositivos CUDA con compute capability SM80 o superior, lo que incluye la A100. NVIDIA también documenta esta estrategia para evitar operaciones independientes por experto.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.pytorch.org\&sz=32)

PyTorch main documentation+1

Esto es particularmente importante para RiNA porque nos permitiría aumentar el número de expertos en el futuro sin añadir un bucle Python y sincronizaciones independientes por cada experto nuevo.

La compatibilidad efectiva con la versión bloqueada en `uv.lock`, el backward y las restricciones de tamaños debe comprobarse antes de adoptarla.

**Prioridad: crítica. No requiere cambiar la matemática de F1.**

### **2.2. Fusionar las proyecciones del experto**

Nuestro experto contiene cinco transformaciones lineales:

\\[ W_g,\quad W_u,\quad W_d,\quad A,\quad B \\]

Podemos reorganizarlas matemáticamente.

Primero:

\\[ \begin{bmatrix} g\\\u\\\a \end{bmatrix} = \begin{bmatrix} W_g\\\W_u\\\A \end{bmatrix}z \\]

Después:

\\[ E_i(z)= \begin{bmatrix} W_d&B \end{bmatrix} \begin{bmatrix} \operatorname{SiLU}(g)\odot u\\\ a \end{bmatrix} \\]

Esta transformación convierte las cinco proyecciones lineales en dos proyecciones fusionadas, preservando la función en aritmética exacta.

Implementación actual

# **5**

Proyecciones lineales por experto

Implementación fusionada

# **2**

Proyecciones lineales por experto

No reduce necesariamente los FLOPs aritméticos, pero sí puede reducir lanzamientos de kernels, lecturas intermedias y sobrecostes.

Además, conserva la distinción matemática entre la rama estable y la plástica. Debemos mantener también su identidad lógica en el optimizador para futuras actualizaciones selectivas.

### **2.3. Optimizar el operador Gated Delta**

El 24 de noviembre de 2026 se publicó **FlashQLA: Efficient Context Parallelism for Gated DeltaNet**.

Reporta mejoras de entre 1,7× y 3,1× en forward y hasta 4,4× en backward respecto a Flash Linear Attention.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org

También NVIDIA publicó el 26 de noviembre una investigación sobre kernels fusionados de cuDNN para cinco variantes de atención lineal.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org

Sin embargo, hay una limitación fundamental: los resultados de FlashQLA se centran en Hopper y Blackwell, mientras que los nuevos kernels de cuDNN citados están destinados a Blackwell. No podemos extrapolar esos resultados a nuestra A100.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub

Lo que sí debemos estudiar es su reformulación algebraica.

Nuestra recurrencia puede expresarse como:

\\[ S_t=S\_{t-1}M_t+N_t \\]

Donde:

\\[ M_t=\alpha_t(I-\beta_t k_tk_t^\top) \\]

\\[ N_t=\beta_t v_tk_t^\top \\]

Para dos transformaciones consecutivas existe una composición asociativa:

\\[ (M_1,N_1)\star(M_2,N_2) = (M_1M_2,N_1M_2+N_2) \\]

Esto permite estudiar técnicas de escaneo paralelo, composición de estados entre chunks y fusión de operaciones.

No obstante, materializar todos los productos de matrices densas podría resultar más costoso que nuestro algoritmo actual. Debemos explotar la estructura de bajo rango de las actualizaciones, no implementar un scan matricial ingenuo.

**RiNA debe conservar su operador propio como backend principal y utilizar FlashQLA y Flash Linear Attention como referencias y comparadores autorizados.**

### **2.4. Optimizar la proyección al vocabulario**

Este es probablemente uno de los componentes más infravalorados de Genesis.

Según nuestro propio análisis en `research/architecture.md`:

### **Distribución analítica del cómputo forward de F1**

LM Head

**58,9%**

Expertos activos

**22,5%**

Resto del núcleo

**18,6%**

Contabilidad analítica del repositorio, no porcentajes de tiempo medidos en GPU.

Casi el 59% de los MACs contabilizados corresponde a la proyección del vocabulario.

Para un batch de 16 × 512, los logits FP32 representan por sí solos 256 MiB.

Apple presentó en ICLR 2025 *Cut Your Losses in Large-Vocabulary Language Models*, que calcula cross-entropy sin almacenar toda la matriz de logits en memoria global.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://machinelearning.apple.com\&sz=32)

Apple Machine Learning Research+1

Podemos estudiar una versión propia de cross-entropy fusionada:

\\[ \mathcal L_t= -w\_{y_t}^{\top}h_t+ \log\sum\_{v=1}^{V}\exp(w_v^\top h_t) \\]

Utilizando reducciones por bloques y log-sum-exp estable.

La primera versión debe preservar exactamente la función objetivo, sin eliminar gradientes pequeños ni aproximar la distribución softmax. La optimización propuesta busca reducir tráfico de memoria, no sacrificar conocimiento.

## **03. Escalado del batch y objetivo de 700k tokens/s**

Antes de cambiar la arquitectura debemos encontrar su punto de saturación real.

### **Rendimiento observado de Genesis**

040K80K120K160K8 × 51216 × 5128 × 1024

FP32, A100-80GB, sin optimizador. Fuente: perfil GPU del repositorio.

Duplicar el batch de 8 a 16 secuencias aumentó el rendimiento aproximadamente un 74%. Eso justifica estudiar batches de 32, 64, 128 y 256 secuencias antes de realizar modificaciones más profundas.

Pero incrementar el batch también cambia la dinámica del aprendizaje, por lo que debemos distinguir el microbatch físico del batch efectivo del optimizador.

### **Simulador de eficiencia**

Rendimiento hipotético

## **940,000 tok/s**

100k

500k

1M

Presupuesto de tokens

30M112M1B10B

Tiempo computacional

# **17.73 min**

Aceleración frente a F1

# **6.53×**

Coste computacional estimado

# **$0.86**

Reducción de tiempo

# **84.7%**

Proyección hipotética con la tarifa de infraestructura registrada en el repositorio. Excluye preparación de datos, arranque, checkpoints y otros sobrecostes.

Alcanzar 700k tokens/s significaría una mejora de aproximadamente 4,86× frente al perfil actual. No bastaría simplemente con eliminar las sincronizaciones: probablemente necesitaríamos mejorar conjuntamente el batch, el dispatch, las fusiones y el backend temporal.

## **04. Integración de ByteDance en la matemática de RiNA**

No quiero copiar sus arquitecturas completas. Quiero extraer los principios que son compatibles con nuestro paradigma.

| Investigación          | Aplicación específica en Genesis                                              |
| ---------------------- | ----------------------------------------------------------------------------- |
| Mixture-of-Loops       | Comunicación eficiente entre estados recurrentes de diferentes profundidades. |
| Recycler               | Conservar información latente entre tokens.                                   |
| Hierarchical Residuals | Separar capacidad representacional de dimensión computacional.                |
| Mixture of Activations | Aumentar la expresividad de los expertos existentes.                          |
| MixerLoop              | Desacoplar recurrencia temporal de ejecución de expertos.                     |

### **4.1. Transferencia entre estados recurrentes**

Mixture-of-Loops de ByteDance estudia la reutilización de información entre diferentes profundidades recurrentes.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org

En lugar de incorporar sus mecanismos de atención y caché KV, podemos estudiar una transferencia causal entre los estados asociativos que RiNA ya posee.

Por ejemplo:

\\[ y_t^{(1)}=S_t^{(1)}q_t^{(1)} \\]

\\[ y_t^{(2)}= S_t^{(2)}q_t^{(2)} + \gamma S\_{t-1}^{(1)}q_t^{(2)} \\]

Con \\(\gamma=0\\) inicialmente.

Esta extensión permite que el segundo loop consulte información del estado anterior del primer loop sin almacenar todos los tokens previos.

El detalle fundamental es que debe acceder al estado correspondiente al prefijo causal, **nunca al estado final de la secuencia completa**.

Es una adaptación matemática propuesta para RiNA, no el operador original de ByteDance.

### **4.2. Recycler ya tiene un equivalente parcial en RiNA**

Recycler conserva el estado oculto del token anterior y lo introduce en el procesamiento del siguiente.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://lf3-static.bytednsdoc.com\&sz=32)

Seed

Pero RiNA ya transporta representaciones continuas mediante sus matrices recurrentes.

Por tanto, nuestra pregunta no es si podemos copiar Recycler, sino:

**¿Qué información pierde el operador Gated Delta que podría recuperarse mediante un estado latente adicional?**

Una implementación experimental podría utilizar un adaptador de bajo rango:

\\[ x_t=e_t+\gamma BA h\_{t-1} \\]

El problema es que introduce una dependencia adicional que podría reducir el paralelismo del entrenamiento. No lo añadiría antes de medir si nuestra memoria actual realmente presenta esa insuficiencia.

### **4.3. Hierarchical Residuals y crecimiento de capacidad**

ByteDance propone desacoplar la anchura del estado residual de la anchura de las operaciones neuronales.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org

Es una idea compatible con nuestra intención de mantener un núcleo fino.

Podemos investigar estados representacionales de mayor dimensión, manteniendo:

\\[ d\_{\text{compute}}=256 \\]

Esto permitiría explorar capacidad adicional sin ampliar simultáneamente todas las matrices de los expertos.

Sin embargo, las matrices de memoria de RiNA escalan cuadráticamente con la dimensión por cabeza. Un crecimiento indiscriminado de la anchura podría destruir precisamente la eficiencia que estamos intentando conseguir.

Consideraría proyecciones de bajo rango o estados complementarios antes de aumentar el ancho completo.

## **05. Una nueva investigación directamente aplicable a nuestra memoria**

24 de noviembre de 2026

## **Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration**

Introduce dos estados recurrentes complementarios: un estado delta que aprende asociaciones actuales y un estado integral que conserva información histórica acumulada.

Fue evaluado en modelos de 340M y 1,3B de parámetros entrenados desde cero.

[Investigación original](https://arxiv.org/abs/2611.32063?utm_source=chatgpt.com)&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org+1

Es especialmente relevante porque aborda una limitación real de los sistemas asociativos: las colisiones y la sobrescritura de memoria.

Una formulación simplificada inspirada en este trabajo para estudiar en Genesis sería:

\\[ I_t=\rho_t I\_{t-1}+(1-\rho_t)S_t \\]

\\[ y_t=S_tq_t+\gamma I_tq_t \\]

Variante conceptual inspirada en Integral DeltaNet; no reproduce íntegramente el operador del paper.

Un segundo estado completo aumentaría nuestra memoria recurrente de 128 a 256 KiB por secuencia, además de añadir cómputo.

Por eso estudiaría primero si puede utilizarse un estado integral comprimido.

Esta línea de investigación me parece más directamente pertinente para Genesis que incorporar atención convencional o Recycler completo.

## **06. Anthropic y la neurogénesis de RiNA**

Las investigaciones de Anthropic del 23 de noviembre sobre la interpretación de neuronas individuales aportan otra pieza importante: estudiar no solamente qué activa una neurona, sino qué contribución produce sobre la representación y la salida del modelo.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://alignment.anthropic.com\&sz=32)

alignment.anthropic.com+1

RiNA puede beneficiarse particularmente de esto porque su reducido tamaño facilita instrumentar todas sus unidades intermedias.

Nuestro banco actual contiene:

Unidades intermedias SwiGLU

# **4.096**

Dimensiones latentes plásticas

# **128**

Son unidades reutilizadas entre los dos loops, no neuronas físicamente duplicadas.

Para cada unidad intermedia podemos medir una aproximación de su contribución:

\\[ u_j= \mathbb E\left[ \left| a_j\frac{\partial\mathcal L}{\partial a_j} \right| \right] \\]

Complementándola con la dirección de salida de la neurona, su frecuencia de utilización, su comportamiento por loop y su importancia para conocimiento previamente adquirido.

La investigación de Dohare et al., publicada en Nature, proporciona evidencia independiente sobre la pérdida de plasticidad y la renovación selectiva de unidades neuronales durante el aprendizaje continuo.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

nature.com

Anthropic nos ayuda a observar las unidades. Continual Backpropagation nos proporciona un mecanismo candidato para renovarlas.

Ninguno de estos trabajos demuestra todavía que podamos trasladar directamente sus resultados a RiNA.

### **6.1. Expandir la rama plástica antes de ampliar el experto**

Nuestra rama actual tiene:

\\[ A_i\in\mathbb R^{16\times256} \\]

\\[ B_i\in\mathbb R^{256\times16} \\]

Podemos ampliar el rango preservando la función:

\\[ A_i'= \begin{bmatrix} A_i\\\C \end{bmatrix} ,\qquad B_i'= \begin{bmatrix} B_i&0 \end{bmatrix} \\]

De manera que:

\\[ B_i'A_i'=B_iA_i \\]

Esta es precisamente una de las transacciones de crecimiento previstas en nuestro contrato F1.

### **Simulador de crecimiento de Foundation**

Rango plástico

**16**

16

64

128

Expertos residentes

**8**

8

32

64

Parámetros totales

# **5.576M**

Parámetros añadidos

## **+0**

Expertos activos por loop

## **1**

MACs adicionales por token

## **+0**

Memoria de pesos FP32

## **21.27 MiB**

Modelo analítico basado en las dimensiones canónicas. Supone todos los expertos disponibles al router, top-1, dos loops y anchura fija. Excluye sobrecostes del despacho y optimizador.

Incrementar el rango de 16 a 32 en todos los expertos solamente añade 65.536 parámetros, aproximadamente un 1,18% del tamaño actual.

Es una forma muy económica de explorar crecimiento estructural antes de aumentar el tamaño completo del modelo.

## **07. Entrenamiento orientado a plasticidad**

El entrenamiento inicial debe seguir siendo next-token prediction sobre el corpus real aprobado. Pero después del primer checkpoint podemos comenzar a diferenciar las velocidades de aprendizaje de sus componentes.

\\[ \theta= \\{\theta_T,\theta_R,\theta_S,\theta_P\\} \\]

| Grupo          | Componente      |
| -------------- | --------------- |
| \\(\theta_T\\) | Núcleo temporal |
| \\(\theta_R\\) | Router          |
| \\(\theta_S\\) | Pesos estables  |
| \\(\theta_P\\) | Pesos plásticos |

En lugar de actualizar todos los parámetros de manera idéntica durante el aprendizaje continuo, estudiaríamos tasas diferenciadas:

\\[ \theta_j^{(t+1)} = \theta_j^{(t)} - \eta_j\mathcal U_j(g_t) \\]

Donde \\(\mathcal U_j\\) representa la actualización del optimizador correspondiente.

La hipótesis sería:

\\[ \eta_P>\eta_S \\]

Mientras que el núcleo temporal y el router podrían recibir actualizaciones controladas o permanecer congelados durante determinadas fases.

Esto no debe aplicarse ciegamente desde el primer token. La rama estable necesita adquirir representaciones útiles antes de que exista conocimiento que proteger.

El criterio de evaluación sería cuánto conocimiento nuevo adquiere RiNA por segundo de GPU, sujeto a preservar capacidades anteriores.

## **08. Orden de integración al proyecto existente**

Propongo incorporar estas líneas de investigación sin cambiar la definición de Foundation F1 ni abrir otra arquitectura independiente.

| ID experimental | Investigación                          | Prioridad                   |
| --------------- | -------------------------------------- | --------------------------- |
| OPT-01          | Batch scaling                          | Crítica                     |
| OPT-02          | GPU grouped expert dispatch            | Crítica                     |
| OPT-03          | Proyecciones fusionadas del experto    | Crítica                     |
| OPT-04          | Cross-entropy fusionada                | Alta                        |
| OPT-05          | Optimización Gated Delta chunk         | Alta                        |
| OPT-06          | Compilación y CUDA Graphs              | Alta                        |
| REC-01          | Recurrencia temporal y MoE desacoplada | Alta                        |
| REC-02          | Transferencia causal entre loops       | Experimental                |
| MEM-01          | Memoria integral complementaria        | Experimental                |
| PLA-01          | Actualización plástica localizada      | Alta tras primer checkpoint |
| PLA-02          | Crecimiento de rango                   | Alta                        |
| PLA-03          | Crecimiento de expertos                | Alta                        |
| PLA-04          | Renovación neuronal selectiva          | Experimental                |
| EXP-01          | Mixture of Activations                 | Experimental                |

Las optimizaciones OPT deben preservar la semántica de F1. Las restantes modifican su comportamiento y necesitan experimentos de aprendizaje independientes.

## **09. Cómo determinar si estamos construyendo un modelo realmente eficiente**

No basta con alcanzar 700k tokens/s si el modelo necesita diez veces más datos para aprender.

La métrica principal debe ser el tiempo necesario para alcanzar una pérdida determinada sobre datos independientes:

\\[ T^\*(\ell)= \min\\{t:\mathcal L\_{\text{val}}(t)\leq\ell\\} \\]

Y para comparar tokenizadores diferentes, debemos utilizar bits por byte sobre el mismo texto de evaluación:

\\[ \operatorname{BPB} = \frac{-\sum_t\ln P(x_t\mid x\_{\<t})} {N\_{\text{bytes}}\ln2} \\]

Esto nos permitirá optimizar conjuntamente velocidad, tokenizer, arquitectura y capacidad de aprendizaje.

La eventual ventaja de RiNA podría surgir no de una sola innovación extraordinaria, sino de la combinación de un operador temporal eficiente, expertos dispersos, memoria compacta, reutilización recurrente y crecimiento localizado.

**Decisión técnica para NIGHTFALL ZERO:** conservar los 5.575.944 parámetros como punto de referencia, optimizar primero su ejecución FP32, y utilizar las investigaciones de ByteDance, Anthropic, Integral DeltaNet y MixerLoop para desarrollar extensiones experimentales sobre la misma arquitectura.
