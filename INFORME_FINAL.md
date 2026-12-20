# Influencia de la comunicación entre agentes en el aprendizaje por refuerzo multiagente y la convergencia al equilibrio de Nash

juntar la introduccion y los objetivos
## 1. Introducción

En los sistemas multiagente, como es el caso estudiado, varios agentes interactúan dentro de un entorno compartido y toman decisiones que pueden influir tanto en sus propios resultados como en los de los demás participantes.
Es sabido que una de las dificultades principales de estos sistemas es que cada agente debe aprender a tomar decisiones teniendo en cuenta que el comportamiento de los otros agentes, que, a su vez, también puede cambiar con el tiempo, haciendo que el entorno al que se enfrenta cada no sea necesariamente estacionario y dificultando así la tarea.

Se pretende que con el algoritmo de aprendizaje por refuerzo se pueda proporcionar una forma de abordar este problema, ya que, mediante la interacción con el entorno, los agentes reciben recompensas y actualizan sus estimaciones sobre la utilidad de las distintas acciones que pueden realizar. En este estudio, se pone el punto de mira en que es posible que cuando los agentes aprenden de manera independiente en un mismo entorno puedan tener ciertas dificultades para anticipar las decisiones de los demás o coordinarse para alcanzar resultados beneficiosos, pero, ¿y si pudieran comunicarse entre ellos? ¿habría alguna diferencia?. Se podría pensar que la comunicación puede proporcionar información adicional que facilite la toma de decisiones, es decir, que conocer las acciones anteriores de otros agentes podría ayudar a identificar patrones de comportamiento, adaptar las propias decisiones y favorecer la coordinación.

En este trabajo se estudia precisamente esta cuestión mediante la comparación de tres escenarios de aprendizaje: uno sin comunicación, otro en el que los agentes intercambian información sobre las acciones realizadas y un tercero en el que se utiliza el mecanismo de comunicación de observaciones implementado en el sistema mediante dos juegos matriciales con estructuras estratégicas diferentes, uno en el que se presenta un único equilibrio de Nash puro (el dilema del prisionero) y otro en el que hay dos equilibrios (la caza del ciervo). Como se ha mencionado, el estudio de la influencio o no de la comunicación sobre al aprendizaje de agentes en un mismo entorno se va a hacer estudiando cómo afecta a la convergencia hacia el equilibrio de Nash, el cual se explicará en que consiste y cómo se ha implementado en secciones futuras.

Para cumplir este objetivo se han implementado dos agentes que utilicen Independent Q-Learning para aprender de manera independiente, desarrollado un entorno que permite ejecutar los dos juegos matriciales comentados anteriormente, incorporado 3 mecanismos de comunicación diferentes entre agentes y comparado el aprendizaje en los tres casos. También se ha analizado la convergencia hacia equilibrios de Nash, estudiado las recompensas obtenidas y la estabilidad del comportamiento de los agentes y analizado la frecuencia de selección de acciones individuales y de perfiles de acción conjunta.

## 3. Fundamentos teóricos e implementación

### 3.1. Aprendizaje por refuerzo y algoritmo Q-Learning

El aprendizaje por refuerzo es un paradigma de aprendizaje automático en el que un agente aprende a tomar decisiones mediante la interacción con un entorno. En cada ronda, el agente selecciona una acción, recibe una recompensa como consecuencia de ella y observa el nuevo estado del entorno y, a partir de estas experiencias, aprende una política que busca maximizar las recompensas acumuladas a lo largo del tiempo.

En este trabajo se hace uso del algoritmo Q-learning, un método de aprendizaje por refuerzo basado en valores que estima la utilidad de ejecutar una acción determinada en un estado concreto, calculada y almacenada en una tabla Q, donde cada estado tiene asociado un valor para cada una de las acciones disponibles.

La actualización de estos valores se realiza mediante la siguiente expresión:

\[
Q(s,a)\leftarrow Q(s,a)+
\alpha\left[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\right]
\]

Donde:

- \(s\): estado actual del agente.
- \(a\): acción seleccionada.
- \(r\): recompensa obtenida tras ejecutar la acción.
- \(s'\): siguiente estado observado.
- \(\alpha\): tasa de aprendizaje, que determina cuánto se modifica el valor Q en cada actualización.
- \(\gamma\): factor de descuento, que determina la importancia de las recompensas futuras.

La actualización de los valores de las tablas Q combina la estimación actual de la acción con un objetivo de aprendizaje basado en la recompensa inmediata y en el mejor valor Q estimado para el siguiente estado. La diferencia entre este objetivo y el valor actual se conoce como error temporal o Temporal Difference Error (error TD como se le denomina en los comentarios de la implementación).

En la implementación, cuando un agente encuentra un estado que todavía no está registrado en su tabla Q, lo incorpora e inicializa a cero los valores de todas las acciones disponibles. De esta forma, los valores se van ajustando progresivamente a partir de la experiencia como pretende el algoritmo.

### 3.2. Independent Q-Learning y selección de acciones

Concretamente, para el aprendizaje multiagente que se ha hecho en este estudio se utiliza el algoritmo Independent Q-Learning, una aproximación en la que cada agente aprende de manera independiente mediante su propia tabla Q, es decir, cada uno actualiza sus estimaciones utilizando sus estados, acciones y recompensas, sin compartir directamente los valores de su tabla Q con el otro agente. El añadir esta independencia en el experimento implica que cada agente aprende mientras interactúa con otro agente cuyo comportamiento también puede cambiar durante el entrenamiento y que, por lo tanto, desde la perspectiva de cada uno, el entorno puede resultar no estacionario.

La selección de acciones se realiza mediante una estrategia epsilon-greedy, que combina exploración y explotación:

- Exploración: con probabilidad \(\epsilon\), el agente selecciona aleatoriamente una de las acciones disponibles.
- Explotación: con probabilidad \(1-\epsilon\), selecciona la acción que presenta el mayor valor Q en el estado actual.

En el caso en el que varias acciones tienen el mismo valor máximo, el código selecciona aleatoriamente entre ellas evitando así que los empates favorezcan siempre a una misma acción.

Además, para evitar que el agente pueda tender experimentar únicamente, durante el entrenamiento, la probabilidad de exploración disminuye progresivamente según la expresión, permitiendo así que al principio del entrenamiento el agente tienda a explorar las acciones y las recompensas que pueden tener y a medida que vaya avanzando en la fase de entrenamiento el agente tienda a explotar aquellas acciones que le proporcionan mayor recompensa:

\[
\epsilon \leftarrow \max(\epsilon_{\min},
\epsilon \cdot \epsilon_{\text{decay}})
\]

Donde \(\epsilon_{\min}\) establece el límite inferior de exploración y \(\epsilon_{\text{decay}}\) controla su reducción.

### 3.3. Implementación de los agentes

La implementación de este algoritmo se realiza mediante la clase `IndependentQLearningAgent`, que representa a cada uno de los agentes participantes en el entorno. Cada instancia mantiene de forma independiente los siguientes elementos:

- Identificador del agente (`agent_id`): permite distinguir a los agentes.
- Conjunto de acciones (`actions`): contiene las acciones que puede seleccionar.
- Tabla Q (`q_table`): almacena los valores estimados para cada combinación de estado y acción.
- Parámetros de aprendizaje (`alpha`, `gamma`): controlan la actualización de los valores Q.
- Parámetros de exploración (`epsilon`, `epsilon_min`, `epsilon_decay`): regulan la selección de acciones durante el entrenamiento.
- Generador aleatorio (`rng`): permite realizar las selecciones aleatorias del agente a partir de una semilla determinada.

Al inicializar cada agente, el código comprueba que los parámetros tengan valores válidos y que el conjunto de acciones no esté vacío ni contenga duplicados, para así detectar configuraciones incorrectas antes de comenzar el entrenamiento.

El funcionamiento de la clase se organiza en los siguientes métodos:

1. `_ensure_state(state)`: comprueba si el estado existe en la tabla Q. Si no está registrado, lo añade e inicializa a cero el valor de todas las acciones disponibles.
2. `select_action(state, explore=True)`: selecciona la acción que ejecutará el agente mediante la estrategia epsilon-greedy. Cuando el parámetro `explore` está activado, aplica la probabilidad de exploración. Si está desactivado, selecciona siempre una acción con el mayor valor Q, resolviendo aleatoriamente los posibles empates.
3. `compute_td_target(reward, next_state)`: calcula el objetivo de aprendizaje temporal a partir de la recompensa recibida y del mayor valor Q estimado en el siguiente estado:
\[
TD_{\text{target}}=r+\gamma\max_{a'}Q(s',a')
\]
4. `update(state, action, reward, next_state, target=None)`: actualiza el valor Q de la acción ejecutada. Para ello, calcula el objetivo temporal —si no se ha proporcionado previamente— y aplica la regla de actualización de Q-Learning.
5. `decay_exploration()`: reduce el valor de \(\epsilon\) multiplicándolo por `epsilon_decay`, sin permitir que sea inferior a `epsilon_min`.
6. `q_snapshot()`: devuelve una copia de la tabla Q del agente. Esta función permite conservar los valores aprendidos y almacenarlos en los resultados de los experimentos.


### 3.4. Comunicación entre agentes

Para estudiar la influencia de la comunicación en el aprendizaje multiagente, se han implementado tres escenarios diferentes:

- Sin comunicación: escenario en el que los agentes no reciben información sobre las acciones del oponente sino que ambos utilizan un estado constante denominado `NO_OBSERVATION`, por lo que sus decisiones se basan únicamente en sus propias estimaciones Q.
- Comunicación de acciones: los agentes tienen la capacidad de intercambiar mensajes de tipo `INFORM` que contienen información sobre las acciones realizadas por el otro agente y gracias a los se incorpora al estado utilizado por el otro agente en la siguiente ronda.
- Comunicación de observaciones: en donde se utiliza un segundo mecanismo de comunicación que permite incorporar información adicional a los estados observados por los agentes, ampliando la información disponible para seleccionar sus acciones, concretamente la recompensa individual que ha recibido el otro agente en la ronda anterior.

En los escenarios con comunicación, la información recibida tiene un retardo de una ronda. Debido a esto, los agentes no conocen la decisión del oponente antes de seleccionar su propia acción en la ronda actual, permitiendo así que se pueda mantener una interacción simultánea y evitar que un agente pueda anticiparse a la decisión del otro dentro de la misma ronda. Además, que existan estas situaciones de comunicación no implica compartir directamente las tablas Q, las políticas internas ni los parámetros de aprendizaje, ya que cada agente conserva su propio proceso de aprendizaje y utiliza los mensajes recibidos únicamente como información adicional para construir su estado.

#### 3.4.1. Implementación del sistema de comunicación

La comunicación ha sido implementada mediante dos clases: `Message`, que definine la estructura de los mensajes intercambiados entre los agentes y `CommunicationChannel`, para la gestión de almacenamiento, envío y recepción de los mismos.

**Clase `Message`**

La clase `Message` utiliza un `dataclass` para representar cada mensaje mediante cuatro atributos:

- `performative`: identifica el tipo de acto comunicativo que, en en el caso de este estudio, se usa únicamente el tipo `INFORM`, indicando así que tipo de información transmite el mensaje.
- `sender`: identifica al agente que envía el mensaje.
- `round_number`: indica la ronda en la que se ha generado.
- `content`: contiene la información transmitida, que puede representar la acción realizada u otros datos utilizados por el mecanismo de comunicación.

La clase incorpora el método `__post_init__`, que valida algunas propiedades de los mensajes al crearlos como si el tipo de mensaje sea `INFORM`, que el emisor corresponda a uno de los dos agentes y que el número de ronda no sea negativo. Además, se utiliza `frozen=True`, impidiendo modificar los atributos del mensaje una vez creado.

**Clase `CommunicationChannel`**

Esta clase gestiona el intercambio de mensajes entre los agentes a través de una lista interna denominada `_messages`, donde se almacenan los mensajes enviados.

Sus principales métodos son:

1. **`send(message)`:** añade un mensaje a la lista de mensajes del canal (`_messages`).
2. **`receive(receiver, round_number)`:** devuelve los mensajes correspondientes a la ronda indicada cuyo emisor sea distinto del receptor, así, cada agente recibe la información enviada por el otro, sin recibir sus propios mensajes.
3. **`clear_before(round_number)`:** elimina los mensajes anteriores al número de ronda indicado, conservando los de esa ronda y los posteriores para poder mantener únicamente la información necesaria para la interacción.
4. **`clear()`:** vacía completamente la lista de mensajes, permitiendo reiniciar el canal cuando sea necesario.


### 3.5. Implementación del entorno multiagente

La interacción entre los dos agentes se coordina mediante la clase `MultiAgentEnvironment`, que integra los agentes de aprendizaje, el juego (cuya implementación se explicará más abajo) y el canal de comunicación y donde se gestiona cada ronda, determina la información disponible para cada agente, recoge las acciones, calcula las recompensas y realiza las actualizaciones de las tablas Q durante el entrenamiento.

**Inicialización del entorno**

Al crear una instancia de esta clase se reciben los siguientes elementos:

- `game`: representa el juego en el que interactúan los agentes y proporciona las recompensas correspondientes a cada combinación de acciones.
- `agent_1` y `agent_2`: son los dos agentes que participan en el entorno, cada uno con su propia tabla Q.
- `communication_mode`: determina el mecanismo de comunicación utilizado, que, como se ha comentado previamente, pueden ser: `none`, `actions` u `observations`.

Además, se inicializa el canal de comunicación, dos estructuras que almacenan la última información recibida del oponente: `last_opponent_action` y `last_opponent_observation` y un contador de rondas, `round_number`, para poder identificar en qué ronda se creó el mensaje.

**Determinación del estado observado**

El método `_state_for(agent_id)` determina qué estado recibe cada agente antes de seleccionar su acción y su funcionamiento depende del modo de comunicación que se encuentre activado en el momento de la llamada al mismo:

- En el modo `none`, ambos agentes reciben siempre el estado constante `NO_OBSERVATION`.
- En el modo `actions`, cada agente recibe la última acción realizada por su oponente. Al comienzo del episodio, 
- En el modo `observations`, cada agente recibe la última recompensa obtenida por su oponente, identificada mediante el estado `OPPONENT_REWARD`.

Tener en cuenta que en el caso de comunicación de acciones, si se encuentra al comienzo del episodio como todavía no existe una acción anterior, se utiliza el estado `NO_PREVIOUS_ACTION` y en el otro caso de comunicación, el de las observaciones, si se encuentra en la misma situación se utiliza `NO_PREVIOUS_OBSERVATION`. Gracias a esto, la información disponible modifica los estados utilizados como índices en las tablas Q a diferencia del modo sin comunicación en el que los agentes solo pueden aprender sobre un único estado constante.

**Ejecución de una ronda**

El método `step()` implementa el ciclo de interacción y aprendizaje, es llamado en cada ronda y realiza las siguientes operaciones:

1. Se incrementa el contador de rondas y se determinan los estados actuales de ambos agentes mediante `_state_for()`.
2. Se seleccionan las acciones de los dos agentes mediante `select_action()` donde la elección entre que pueda haber exploración o no depende del parámetro `explore`, que permite utilizar epsilon-greedy durante el entrenamiento o una selección greedy durante la evaluación.
3. Una vez seleccionadas ambas acciones, se consulta el método `get_rewards()` del juego para obtener las recompensas correspondientes.
4. Se determinan los siguientes estados de cada agente, dependiendo del modo de comunicación y de la información que acaba de producirse. En el caso en el que se haya alcanzado el final del episodio, se utiliza el estado inicial correspondiente para evitar que la última información se arrastre al siguiente episodio.
5. Si el parámetro `learn` está activado, se calculan los objetivos temporales (TD) de ambos agentes antes de actualizar cualquiera de las tablas, de manera que ambos utilizan los valores disponibles antes de las actualizaciones de esa ronda, y, posteriormente, se actualizan sus respectivas tablas Q mediante el método `update()`. 
6. Si existe comunicación, cada agente genera un mensaje de tipo `INFORM` con la información correspondiente a su caso de comunicación concreta. En el caso de comunicación de acciones, `actions`, el contenido es la acción realizada; en el otro caso, el de comunicación de observaciones, `observations`, es la recompensa obtenida por el propio agente.
7. Los mensajes se envían al canal y cada agente recibe el mensaje cuyo emisor es el otro agente, preparada para ser usada en la siguiente ronda.
8. Finalmente, si el aprendizaje está activado, se reduce el valor de epsilon de ambos agentes mediante `decay_exploration()`.

El método devuelve un diccionario con información de la ronda, incluyendo los estados, las acciones, las recompensas, los siguientes estados y los valores de epsilon, que se guarda y se usa más tarde para poder calcular las métricas de evaluación.

**Separación entre entrenamiento y evaluación**

La implementación desarrollada distingue las dos fases mediante los parámetros `learn` y `explore` del método `step()`. En el caso de encontrarse en la fase de entrenamiento se activa el aprendizaje y la exploración, de modo que los agentes seleccionan acciones mediante epsilon-greedy, actualizan sus tablas Q y reducen progresivamente epsilon, mientras que en el caso de estar en la fase de evaluación se desactiva la exploración y se utiliza una selección greedy. Además, al establecer `learn=False`, no se actualizan las tablas Q ni se reduce epsilon. Así, se evalúa el comportamiento aprendido sin modificar el conocimiento adquirido durante el entrenamiento.

El método `reset_episode()` reinicia la información de comunicación almacenada y vacía el canal de mensajes para poder comenzar cada episodio sin información pendiente del anterior, mientras que las tablas Q de los agentes se mantienen.

### 3.6. Identificación de los equilibrios de Nash y perfiles Pareto-eficientes

Para evaluar el comportamiento de los agentes es necesario identificar previamente los equilibrios de Nash del juego y los perfiles de acciones Pareto-eficientes. Se elige identificar ambos conceptos ya que analizan dimensiones diferentes: mientras que el equilibrio de Nash representa una situación de estabilidad estratégica, la eficiencia de Pareto permite valorar la calidad del resultado conjunto.

En la implementación se ha realizado la identificación de ambos conceptos mediante dos funciones independientes que utilizan las acciones disponibles y la función de recompensas del juego.

La primera de ellas, la función `find_pure_nash_equilibria()` identifica todos los equilibrios de Nash en estrategias puras de un juego de dos agentes, considerando que un perfil de acciones constituye un equilibrio de Nash cuando ningún agente puede aumentar su recompensa modificando unilateralmente su acción, suponiendo que el otro mantiene la suya.

Para poder comprobar esta condición, la función recorre todas las combinaciones posibles de acciones del juego y, para cada uno de los perfiles que identifica, calcula las recompensas obtenidas por ambos agentes y determina cuál sería la mejor recompensa que podría conseguir cada uno modificando individualmente su acción, mientras el otro mantiene la suya. Si las recompensas del perfil actual son iguales o superiores a las mejores recompensas que cada agente podría conseguir mediante ese cambio unilateral, el perfil se incorpora a la lista de equilibrios de Nash.

La función también utiliza una tolerancia numérica (`tolerance`) para evitar que pequeñas diferencias de precisión en los cálculos afecten a la identificación de los equilibrios, permitiendo que existan empates: si un agente puede cambiar de acción sin mejorar su recompensa, el perfil puede seguir siendo un equilibrio.

Por otro lado, la segunda de las funciones, la función `find_pareto_efficient_profiles()` identifica los perfiles que no están dominados por ningún otro perfil de acciones, es decir, un perfil de accín se considera que es Pareto-eficiente cuando no existe otra combinación de acciones que permita mejorar la recompensa de al menos un agente sin reducir la del otro. En este caso, para poder identificarlos, la función genera todas las combinaciones posibles de acciones y compara cada una con las restantes. Si encuentra otro perfil que proporciona una recompensa igual o superior a ambos agentes y estrictamente superior a uno de ellos, considera que el perfil original está dominado y lo descarta. Al igual que en la función anterior, se utiliza una tolerancia numérica para gestionar posibles diferencias de precisión.

En este estudio se ha considerado que la identificación de ambos conceptos es necesaria porque alcanzar un equilibrio de Nash no garantiza que los agentes hayan conseguido el resultado más beneficioso para ambos. Por ejemplo, en caso del juego del dilema del prisionero, el perfil (D, D) constituye un equilibrio de Nash, aunque ambos agentes obtendrían una recompensa mayor si alcanzasen (C, C). En cambio, en el juego de la caza del ciervo, ambos equilibrios de Nash son Pareto-eficientes, aunque (S, S) proporciona una recompensa superior a los dos agentes.

Así, la implementación de estas funciones permiten obtener las referencias teóricas necesarias para analizar los resultados experimentales posteriormente, ya que los equilibrios de Nash sirven para medir la convergencia estratégica de los agentes, mientras que los perfiles Pareto-eficientes permiten estudiar la eficiencia de los resultados alcanzados. De esta manera, se puede evaluar no solo si los agentes convergen hacia una situación estable, sino también la calidad de dicha solución y la posible influencia de los mecanismos de comunicación en ambos aspectos.

## 4. Juegos utilizados

Para estudiar diferentes tipos de interacción estratégica se utilizan dos juegos matriciales: el dilema del prisionero y la caza del ciervo. Se han considerado estos dos juegos ya que ambos son juegos de dos agentes con dos acciones disponibles para cada uno, pero presentan estructuras de recompensas diferentes, permitiendo analizar tanto una situación de conflicto entre el beneficio individual y el conjunto como un problema de coordinación entre agentes.

### 4.1. Implementación general de los juegos matriciales

Los juegos se implementan mediante una clase abstracta denominada `MatrixGame`, que establece la estructura común que deben seguir los juegos utilizados en los experimentos a través del nombre del juego (`name`) y el conjunto de acciones disponibles (`actions`). Además, establece mediante el método abstracto `get_rewards()` que cada juego debe implementar una función capaz de devolver las recompensas correspondientes a cualquier combinación de acciones de los dos agentes.

A partir de esta estructura común que van a heredar los dos juegos, la clase proporciona varias propiedades y métodos:

- `payoff_matrix`: construye la matriz de recompensas recorriendo todas las combinaciones posibles de acciones y obteniendo sus recompensas mediante `get_rewards()`.
- `nash_equilibria`: calcula los equilibrios de Nash en estrategias puras utilizando la función `find_pure_nash_equilibria()`.
- `pareto_efficient_profiles`: obtiene los perfiles Pareto-eficientes mediante `find_pareto_efficient_profiles()`.
- `efficient_equilibria`: identifica los perfiles que cumplen simultáneamente las condiciones de equilibrio de Nash y eficiencia de Pareto.
- `is_nash_equilibrium()`: comprueba si una combinación concreta de acciones constituye un equilibrio de Nash.
- `is_efficient_equilibrium()`: comprueba si una combinación de acciones pertenece al conjunto de equilibrios de Nash Pareto-eficientes.

La definición de esta estructura permite definir distintos juegos manteniendo una misma interfaz y reutilizando los procedimientos de cálculo de equilibrios y eficiencia.

### 4.2. Dilema del prisionero

En el dilema del prisionero, cada agente puede elegir entre cooperar (C) o traicionar (D). Las recompensas se definen de la siguiente manera:

| | Agente 2: C | Agente 2: D |
|---|---:|---:|
| Agente 1: C | (3, 3) | (0, 5) |
| Agente 1: D | (5, 0) | (1, 1) |

Las recompensas cumplen el orden:

\[
T>R>P>S
\]

Donde \(T\) representa la tentación de traicionar, \(R\) la recompensa por la cooperación mutua, \(P\) el castigo por la traición mutua y \(S\) la recompensa del agente que coopera mientras el otro traiciona.

En la implementación se utilizan los valores \(T=5\), \(R=3\), \(P=1\) y \(S=0\), debido a que esta distribución hace que la traición sea una estrategia dominante para ambos agentes: independientemente de la acción del oponente, traicionar proporciona una recompensa individual mayor que cooperar.

Por este motivo, el único equilibrio de Nash es:

\[
(D,D)
\]

Sin embargo, ambos agentes obtendrían una recompensa superior si cooperasen:

\[
(C,C)
\]

Por tanto, el equilibrio de Nash, como se ha comentado en secciones previas, no es Pareto-eficiente, haciendo que este juego permita estudiar si la comunicación influye en la elección de acciones y en la frecuencia con la que se alcanza el equilibrio, aunque dicho equilibrio no sea el resultado que maximiza el beneficio conjunto.

En el código, el juego se implementa mediante la clase `PrisonersDilemma`, que hereda los atributos y los métodos de `MatrixGame`. A través del constructor de la clase se definen las acciones disponibles y se almacenan las cuatro combinaciones de recompensas en el diccionario `payoffs`. Además, el método `get_rewards()` devuelve las recompensas asociadas a una combinación de acciones, mientras que `_validate()` comprueba que ambas acciones pertenezcan al conjunto permitido.

### 4.3. Caza del ciervo

En el juego de la caza del ciervo trata de que cada agente tiene que elegir entre cazar un ciervo (S) o una liebre (H). Las recompensas de escoger cazar a uno o a otro se definen de la siguiente manera:

| | Agente 2: S | Agente 2: H |
|---|---:|---:|
| Agente 1: S | (4, 4) | (0, 3) |
| Agente 1: H | (3, 0) | (2, 2) |

Haciendo que este juego presente dos equilibrios de Nash:

\[
(S,S)\quad\text{y}\quad(H,H)
\]

Ambos conjuntos de acciones son Pareto-eficientes, aunque el perfil \((S,S)\) proporciona una recompensa superior a los dos agentes, siendo por lo tanto el resultado más beneficioso para ambos, pero requiriendo coordinación por parte de los dos agentes en sus decisiones. En cambio, el perfil \((H,H)\), proporciona una recompensa menor, pero constituye una alternativa en la que ambos agentes pueden mantener su decisión sin tener incentivos para desviarse unilateralmente. Así, este juego permite estudiar un problema de coordinación en el que los agentes deben decidir entre una opción de mayor recompensa que depende de la cooperación mutua y otra alternativa menos beneficiosa, pero que también constituye un equilibrio.

En la implementación, este juego se define mediante la clase `StagHunt`, e, igual que el anterior, también hereda de `MatrixGame`. De la misma manera que el dilema del prisionero, el constructor establece las acciones disponibles y almacena las recompensas de cada combinación en `payoffs`. A través del uso de los métodos `get_rewards()` y `_validate()` se pueden consultar las recompensas y comprobar que las acciones seleccionadas sean válidas.

## 5. Diseño experimental e implementación

### 5.1. Arquitectura del sistema

El sistema implementado se estructura en varios módulos que separan la lógica de aprendizaje, la interacción entre agentes y la ejecución y evaluación de los experimentos:

- Agentes: implementan Independent Q-Learning permitiendo que cada agente mantenga su propia tabla Q, seleccione acciones mediante una política \(\varepsilon\)-greedy y actualice sus valores a partir de las recompensas y los estados observados.
- Entorno: coordina la interacción entre los dos agentes y el juego mediante la determinación de los estados disponibles, recolección de las acciones, obtención de las recompensas y gestión de las transiciones entre estados.
- Canal de comunicación: almacena y distribuye los mensajes intercambiados entre los agentes. Permite consultar los mensajes recibidos durante la ronda y eliminar los mensajes anteriores.
- Mensajes: representan la información transmitida entre los agentes e incluyen el tipo (`INFORM`), el emisor, el número de ronda y el contenido transmitido.
- Juegos: implementan las matrices de recompensas de ambos juegos estudiados, Dilema del Prisionero y Stag Hunt, y la identificación de los equilibrios de Nash y los perfiles Pareto-eficientes.
- Métricas: calculan los indicadores utilizados para evaluar el aprendizaje y la convergencia, tanto durante el entrenamiento como en la fase de evaluación.
- Experiment Runner: coordina las ejecuciones para cada juego, escenario y semilla, recopila los resultados, genera los conjuntos de datos y los almacena en archivos CSV.
- Visualización: genera las gráficas a partir de los resultados obtenidos, facilitando la comparación entre los distintos escenarios.

Esta arquitectura permite mantener separadas las responsabilidades de cada componente y comparar los efectos de los distintos modos de comunicación sin modificar el algoritmo de aprendizaje de los agentes.

### 5.2. Configuración de los experimentos

Para cada juego se ejecutan tres escenarios experimentales:

1. Sin comunicación (`none`): los agentes no intercambian información y reciben una observación constante, por lo que no disponen de información sobre las acciones o recompensas anteriores del oponente.
2. Comunicación de acciones (`actions`): cada agente transmite la acción que ha seleccionado para que en la ronda siguiente, el otro agente puede utilizar esa acción anterior para construir su estado.
3. Comunicación de observaciones (`observations`): cada agente transmite la recompensa que ha obtenido que será usada en la ronda siguiente como parte del estado del agente receptor.

Los dos agentes comienzan cada ejecución con las tablas Q vacías y, con el objetivo de facilitar la reproducibilidad, se utilizan 50 semillas aleatorias. Los dos agentes de una misma ejecución reciben semillas distintas: la del primero coincide con la semilla del experimento y la del segundo se obtiene sumándole 100.

La configuración baseline utiliza los siguientes parámetros:

| Parámetro | Valor |
|---|---:|
| Semillas | 50 |
| Episodios de entrenamiento por semilla | 20 |
| Rondas por episodio | 500 |
| Rondas de evaluación | 500 |
| Tasa de aprendizaje (\(\alpha\)) | 0,1 |
| Factor de descuento (\(\gamma\)) | 0,95 |
| Exploración inicial (\(\varepsilon\)) | 1,0 |
| Exploración mínima | 0,05 |
| Decaimiento de exploración | 0,995 |
| Ventana de convergencia | 50 rondas |

La tasa de aprendizaje \(\alpha\) determina cuánto se modifican los valores Q en cada actualización, mientras que el factor de descuento \(\gamma\) establece la importancia de las recompensas futuras respecto a las inmediatas. El parámetro \(\varepsilon\) controla la probabilidad de seleccionar una acción aleatoria durante la exploración y, como se ha comentado en la explicación de la implementación de la función `step()` anteriormente, su valor disminuye progresivamente mediante el factor de decaimiento, sin bajar del mínimo establecido.

### 5.3. Desarrollo de la ejecución experimental

Cada combinación de juego, escenario de comunicación y semilla constituye una ejecución independiente y, en cada una de ellas, se crean un nuevo juego, dos agentes y un entorno con el modo de comunicación correspondiente. Durante la fase de entrenamiento se ejecutan 20 episodios de 500 rondas cada uno, en el que, al comenzar cada uno se reinicia la memoria de las acciones o recompensas anteriores del oponente y se vacía el canal de comunicación pero se mantienen las tablas Q y los valores de exploración de los agentes. A su vez, en cada ronda, el entorno obtiene los estados de ambos agentes y estos seleccionan sus acciones, a través de las cuales se calculan las recompensas correspondientes y, en el caso en el que el escenario incluye comunicación, los agentes intercambian mensajes con la información definida para ese modo y el contenido recibido queda disponible para construir el estado de la ronda siguiente.

Si se encuentra en fase de aprendizaje, además, cada agente calcula su objetivo temporal de diferencia (TD) y actualiza su tabla Q, se reduce el valor de \(\varepsilon\) y al finalizar cada episodio se calculan las métricas correspondientes a las rondas que lo componen. Cuando ya se completan todos los episodios de entrenamiento, se guardan las tablas Q aprendidas y comienza la fase de evaluación, en la que se hacen 500 rondas adicionales en las que los agentes utilizan una política greedy, es decir, seleccionan las acciones con mayor valor Q. En esta fase, no se actualizan las tablas Q ni se reduce el valor de \(\varepsilon\) y, en el caso en el que varias acciones tengan el mismo valor máximo, la selección se realiza aleatoriamente entre ellas.

### 5.4. Almacenamiento de resultados

El sistema registra información, los estados, las acciones, las recompensas, los estados siguientes y los valores de exploración de los agentes, las tablas Q al finalizar el entrenamiento, tanto a nivel de ronda como a nivel de ejecución. Estos datos se exportan en archivos CSV diferenciados para las rondas de entrenamiento, los resúmenes de cada ejecución, las tablas Q, los resultados agregados y las rondas y resúmenes de evaluación, para luego poder analizar la evolución del aprendizaje, comparar los escenarios de comunicación y estudiar si las políticas obtenidas conducen a perfiles de acción que coinciden con los equilibrios de Nash de cada juego.

## 6. Métricas de evaluación

Para comparar los resultados de los experimentos se utilizan diferentes métricas que permiten analizar la convergencia hacia los equilibrios de Nash, las recompensas obtenidas y la estabilidad de las decisiones de los agentes. Estas métricas se calculan tanto durante el entrenamiento como en la fase de evaluación y se guardan, como se ha comentado en la sección anterior, en archivos CSV para luego poder acceder a ellas y representarlas en gráficas para poder analizar los resultados obtenidos:

### 6.1. Tasa de convergencia

Se considera que los agentes han convergido cuando seleccionan el mismo perfil de acciones correspondiente a un equilibrio de Nash durante un número determinado de rondas consecutivas, en este trabajo concretamente una ventana de 50 rondas. La tasa de convergencia representa la proporción de episodios en los que se cumple esta condición:

\[
\text{Tasa de convergencia} =
\frac{\text{Episodios convergentes}}{\text{Total de episodios}}
\]

### 6.2. Tiempo de convergencia

Mide el número de ronda en el que comienza la primera ventana consecutiva que cumple la condición de convergencia y para calcular el tiempo medio de convergencia se consideran únicamente los episodios que han convergido. De esta forma, se puede estudiar no solo en qué proporción de ejecuciones se alcanza un equilibrio, sino también cuánto tarda en aparecer una secuencia estable de selección de dicho equilibrio.

### 6.3. Recompensa media

Se calcula la recompensa media obtenida por cada agente y la recompensa media conjunta, definida como la media de la suma de las recompensas de ambos agentes en cada ronda. Esta métrica permite comprobar si las decisiones aprendidas proporcionan resultados beneficiosos para los agentes y comparar el rendimiento obtenido en los diferentes escenarios y destaca principalmente en el juego de la caza del ciervo, donde alcanzar el perfil \((S,S)\) permite obtener recompensas superiores a las del equilibrio \((H,H)\).

### 6.4. Frecuencia de selección de equilibrios de Nash

Mide la proporción de rondas en las que los agentes seleccionan conjuntamente cada uno de los equilibrios de Nash del juego y se calcula por separado para cada equilibrio, lo que permite distinguir, por ejemplo, si en la caza del ciervo los agentes tienden a coordinarse en \((S,S)\) o permanecen en \((H,H)\). Además, se calcula la proporción total de rondas en las que el perfil de acciones seleccionado corresponde a algún equilibrio de Nash, independientemente de cuál sea pudiendo así analizar la frecuencia con la que se alcanzan perfiles de equilibrio, aunque no implica por sí sola que exista convergencia sostenida.

### 6.5. Frecuencia de selección de equilibrios eficientes

Se calcula la proporción de rondas en las que los agentes seleccionan perfiles identificados como Pareto-eficientes para poder estudiar si las decisiones conjuntas conducen a resultados en los que no es posible mejorar la recompensa de un agente sin perjudicar al otro. Esta métrica es útil para poder distinguir entre estabilidad estratégica y eficiencia, como se ha explicado en secciones anteriores, un perfil puede ser un equilibrio de Nash sin ser Pareto-eficiente, como ocurre con \((D,D)\) en el Dilema del Prisionero.

### 6.6. Estabilidad del comportamiento

Se calcula mediante la distancia de variación total entre las distribuciones empíricas de las acciones seleccionadas en dos ventanas consecutivas:

\[
TV(P,Q)=\frac{1}{2}\sum_a |P(a)-Q(a)|
\]

Donde \(P\) y \(Q\) representan las distribuciones de frecuencia de selección de acciones en las dos ventanas comparadas. Esta distancia se calcula por separado para cada agente y posteriormente se obtiene la media de ambos valores y para poder calcularlo se utiliza las dos últimas ventanas del historial, con un tamaño máximo de 50 rondas cada una. Para los resultados que dan valores próximos a cero indican que las frecuencias de selección de acciones han cambiado poco entre ambas ventanas y, en el caso contrario, valores más elevados reflejan una mayor variación en el comportamiento.

### 6.8. Frecuencia de selección de acciones

Se calcula la proporción de veces que cada agente selecciona cada una de las acciones disponibles durante el historial analizado pudiendo así identificar patrones de comportamiento individual y comparar las decisiones tomadas en los escenarios con comunicación y sin comunicación.

### 6.9. Distribución de perfiles de acción conjunta

Se calcula la frecuencia con la que los dos agentes seleccionan simultáneamente cada combinación posible de acciones.

En el Dilema del Prisionero se estudian los perfiles:

- \((C,C)\)
- \((C,D)\)
- \((D,C)\)
- \((D,D)\)

En la caza del ciervo se estudian:

- \((S,S)\)
- \((S,H)\)
- \((H,S)\)
- \((H,H)\)

Esta métrica permite distinguir entre la selección individual de una acción y la coordinación efectiva entre ambos agentes. Por ejemplo, que cada agente seleccione ciervo con una frecuencia elevada no implica necesariamente que ambos lo seleccionen simultáneamente ya que para alcanzar el perfil \((S,S)\), las dos decisiones deben coincidir en la misma ronda.

## 7. Resultados experimentales

En este apartado se presentan los resultados obtenidos para los dos juegos y los tres diferentes escenarios de comunicación y los respectivos análisis de cada uno de ellos.

### 7.1. Dilema del prisionero

#### 7.1.1. Frecuencia de selección de acciones

Los resultados muestran que en los tres escenarios predomina la selección de la acción D (defección) frente a C (cooperación) y que ambos agentes presentan un comportamiento prácticamente idéntico en las distintas situaciones, excepto en la fase de evaluación de la comunicación de acciones en la que el agente 2 suele elegir con más frecuencia la acción D que el agente 1.

Estos resultados son coherentes con la estructura del dilema del prisionero, en el que la defección constituye una estrategia dominante y (D,D) es el único equilibrio de Nash. Sin embargo, la comunicación parece reducir ligeramente la tendencia individual a desertar y aumentar levemente la tendencia a la cooperación pero de manera tan leve que no consigue cambiar la acción predominante.

![Frecuencia de selección de acciones](results/baseline/prisoners_dilemma/plots/prisoners_dilemma_action_frequencies.png)

### 7.1.2. Evolución de la frecuencia de selección de acciones

En los tres escenarios de comunicación se observa un incremento rápido de la frecuencia de defección durante las primeras rondas, que alcanza valores superiores al 85-90 % y que se mantiene como la predominan durante el resto del entrenamiento. Se puede ver como en los casos de aprendizaje sin comunicación y comunicación de acciones presentan comportamientos similares, con frecuencias de defección generalmente próximas al 90-95 % y una selección reducida de la cooperación. En cambio, el segundo caso de comunicación, el escenario de comunicación de observaciones presenta una frecuencia de cooperación más elevada, que durante buena parte del entrenamiento se sitúa aproximadamente entre el 10 % y el 20 %.

Los resultados casi idénticos para ambos agentes, lo que refleja una tendencia común hacia la selección de la defección, independientemente del escenario de comunicación y se mantiene coherente con la estructura del juego estudiado cuyo único equilibrio de Nash es el perfil \((D,D)\). No obstante, como las frecuencias individuales no permiten determinar directamente la frecuencia con la que ambos agentes seleccionan simultáneamente dicho equilibrio se ha complementado esta gráfica con otra del análisis de los perfiles de acción conjunta y de la tasa de convergencia sostenida para evaluar la coordinación y la convergencia al equilibrio de Nash.

![Evolución de la frecuencia de selección de acciones](results/baseline/prisoners_dilemma/plots/prisoners_dilemma_action_frequency_evolution.png)

#### 7.1.3. Tasa de convergencia

Se puede ver como el escenario sin comunicación obtiene los mejores resultados durante el entrenamiento y la evaluación, seguido del escenario de comunicación de acciones y del de comunicación de observaciones. Esta última presenta la menor tasa de convergencia durante el entrenamiento, lo que puede refuerza la idea de que disponer de más información no garantiza un aprendizaje más eficiente. De esta gráfica también destacan la mejora de los escenarios durante la evaluación, lo cual puede estar relacionado con la desactivación de la exploración, permitiendo así observar las políticas aprendidas sin introducir nuevas acciones exploratorias y valorar si las políticas obtenidas durante el entrenamiento mantienen un comportamiento estable sin la influencia de la exploración.

![Tasa de convergencia](results/baseline/prisoners_dilemma/plots/prisoners_dilemma_convergence.png)

#### 7.1.4. Tiempo medio de convergencia

Según los resultados obtenidos, el que tarda menos tiempo en converger es el escenario sin comunicación, puede ser debido a que tiene menos información con la que poder seleccionar una acción, seguido de los escenarios con comunicación tanto de acciones como de observaciones, que están muy cerca entre ellos. Las diferencias entre los son muy pequeñas, ya que los tres escenarios se encuentran aproximadamente entre las 150 y las 160 rondas para llegar a la convergencia. Esto sugiere que la incorporación de información adicional no acelera necesariamente el aprendizaje y que puede incluso introducir cierta dificultad para identificar el comportamiento estable.

Una posible explicación es que, sin comunicación, los agentes trabajan con un único estado de observación a diferencia de las otras dos situaciones con las que cuenta con el estado anterior elegido del otro agente o con la recompensa ganada de la ronda anterior, amplicando así el espacio de estados haciendo que los agentes deben aprender valores Q asociados a diferentes situaciones y haciendo que las experiencias se repartan entre más estados y realentice la estimación de sus valores.

En el caso de la evaluación, independientemente del escenario de comunicación en el que se encuentren los agentes, los tiempos de convergencia son prácticamente nulos indicando que las políticas aprendidas durante el entrenamiento ya generan un comportamiento estable desde las primeras rondas de evaluación, según el criterio de convergencia utilizado.

![Tiempo medio de convergencia](results/baseline/prisoners_dilemma/plots/prisoners_dilemma_convergence_time.png)

#### 7.1.5. Distribución de perfiles de acción conjunta

La distribución de perfiles conjuntos muestra que (D,D) sobresale en todos los escenarios, aunque el reparto de los perfiles restantes cambia dependiendo de la comunicación y de la fase experimental.

En el caso de que los agentes no se puedan comunicar entre ellos durante la fase de entrenamiento (D,D) es el perfil predominante, mientras que los perfiles (C,D) y (D,C) presentan frecuencias similares y superiores a (C,C).
Esto indica que, cuando aparece cooperación durante el entrenamiento, no necesariamente se produce de manera simultánea ya que en algunas rondas un agente coopera mientras el otro deserta. En cambio, durante la evaluación, prácticamente solo aparecen (D,D) y una proporción mínima de (C,C), los agentes tienden a generar decisiones conjuntas más consistentes al desactivar la exploración.

Entrando a los casos de comunicación entre los agentes, en el que se comunican las acciones durante el entrenamiento se mantiene un patrón parecido al escenario sin comunicación, aunque aumenta ligeramente la proporción de (C,C), debido a una pequeña reducción de (D,D). Y, durante la evaluación, a diferencia del caso de sin comunicación los perfiles asimétricos siguen teniendo presencia ya que (C,D) y (D,C) presentan frecuencias superiores a (C,C), aunque sus proporciones relativas son reducidas respecto a (D,D), sugiriendo que compartir las acciones no garantiza que los agentes adopten decisiones cooperativas simultáneas, pueden aparecer situaciones en las que uno coopera y el otro deserta.

Y, en el otro caso de comunicación, la primera gráfica que se ha observado en este análisis muestra que este escenario aumenta la selección individual de C, pero, para determinar si ese aumento se traduce en una mayor cooperación conjunta es necesario observar el perfil (C,C). Al ver la la gráfica actual se puede ver que aunque disminuya la selección del par de acciones (D, D) no significa que aumente (C, C) sino que se reparte la selección entre los perfiles asimétricos, es decir, representan situaciones en las que solo uno de los agentes coopera.

Por lo tanto, estas distribuciones muestran que la comunicación modifica las frecuencias de las acciones individuales, pero sus efectos sobre la coordinación hacia (C,C) son más limitados ya que la cooperación individual no implica necesariamente coordinación entre agentes.

![Distribución de perfiles de acción conjunta](results/baseline/prisoners_dilemma/plots/prisoners_dilemma_joint_action_distribution.png)

#### 7.1.6. Frecuencia de selección del equilibrio de Nash

Esta gráfica es más útil en juegos donde existen dos equilibrios de Nash, como por ejemplor el otro juego estudiado en este trabajo, la caza del ciervo. Al tratarse del único equilibrio de Nash del Dilema del Prisionero, todos los episodios que cumplen el criterio de convergencia lo hacen necesariamente hacia el perfil \((D,D)\). Por tanto, esta gráfica permite comparar qué proporción de ejecuciones consigue alcanzar de forma sostenida dicho equilibrio en cada uno de los escenarios: sin comunicación, con comunicación de acciones y con comunicación de observaciones.

![Frecuencia de selección del equilibrio de Nash](results/baseline/prisoners_dilemma/plots/prisoners_dilemma_nash_equilibria.png)

#### 7.1.7. Estabilidad del comportamiento

Los valores son bajos en todos los escenarios, lo que indica que las frecuencias de selección de acciones cambian relativamente poco entre las ventanas analizadas. Pero, entre las 3 situaciones, la que presenta la mayor variación es la comunicación de observaciones durante el entrenamiento, mientras que el escenario sin comunicación presenta la menor. En el caso de la fase de evaluación, los valores prácticamente nulos indican que el comportamiento de los agentes se mantiene muy estable una vez desactivada la exploración y seleccionan las acciones con las políticas aprendidas en el entrenamiento.

Estos resultados son coherentes con los resultados obtenidos de la gráfica de convergencia: los agentes parecen haber aprendido políticas relativamente estables, especialmente en el escenario sin comunicación.

![Estabilidad del comportamiento](results/baseline/prisoners_dilemma/plots/prisoners_dilemma_policy_stability.png)

#### 7.1.8. Recompensas en entrenamiento y evaluación

Según los resultados obtenidos, la comunicación de observaciones durante el entrenamiento obtiene las recompensas más elevadas, seguida de la comunicación de acciones durante la evaluación y el entrenamiento, lo cual frente a los resultados obtenidos cuando se han observado las métricas de convergencia se puede decir que se puede dar que el escenario que obtiene mejores recompensas no es necesariamente el que converge con mayor frecuencia o rapidez, demostrando así que conseguir una recompensa elevada y alcanzar un equilibrio de Nash son objetivos diferentes.

En el dilema del prisionero, por ejemplo, la cooperación mutua (C,C) proporciona una recompensa de 3 a cada agente, mientras que el equilibrio (D,D) proporciona solamente 1 a cada uno, pero como se ha visto en la gráfica de distribución de perfiles, el escenario de comunicación de observaciones ha sido el que ha probamos un mayor número de veces con aquellas acciones que dan lugar a recompensas asimétricas.

![Recompensas en entrenamiento y evaluación](results/baseline/prisoners_dilemma/plots/prisoners_dilemma_rewards.png)

### 7.2. Caza del ciervo

#### 7.2.1. Frecuencia de selección de acciones

Los resultados muestran que los agentes seleccionan la liebre (H) con mayor frecuencia que el ciervo (S) independientemente del escenario de comunicación en el que se encuentre y, como en el caso del dilema del prisionero, los dos agentes presentan comportamientos prácticamente idénticos. Como se ve en la gráfica presentada, la distribución de la frecuencia de selección en el escenario sin comunicación independientemente de que el agente se encuentre en la fase de entrenamiento o evaluación suele situarse la selección de H alrededor del 90% mientras que la selección de S cae sobre el 15%. Respecto a los casos que cuentana con comunicación entre los agentes, el primero de ellos, comunicación de acciones, en fase de entrenamiento tiene unos resultados parecidos y, parece que en la fase de evaluación disminuye la selección de S levemente, a diferencia del tercer de los casos, la comunicación de recompensas. Este caso es el que más destaca de los tres ya que hay una bajada notable en la frecuencia de selección de la liebre y parece que los agentes se plantean más la selección del ciervo, aunque no tanto como para terminar siendo predominante frente a la liebre.

Estos resultados indican que la comunicación de observaciones modifica considerablemente las preferencias individuales de los agentes y, a diferencia del dilema del prisionero, donde la comunicación aumenta la cooperación pero mantiene la defección como acción claramente predominante, en la caza del ciervo el incremento de la selección de S es algo más acusado. Una posible interpretación es que compartir información adicional favorece que los agentes asuman un mayor riesgo para intentar conseguir una recompensa conjunta superior, pero hay que tener en cuenta que aunque la frecuencia de selección de la S sea mayor entre los agentes, no tiene porque coincidir con que coincidan ambos haciendo la misma selección en la ronda, por lo que, igual que se ha hecho en el análisis del juego anterior, para comprobar si existe una mejora real de la coordinación es necesario analizar la distribución de perfiles conjuntos.

![Frecuencia de selección de acciones](results/baseline/stag_hunt/plots/stag_hunt_action_frequencies.png)

### 7.2.2. Evolución de la frecuencia de selección de acciones

En los tres escenarios, con y sin comunicación, se observa un cambio rápido durante las primeras rondas, caracterizado por un aumento de la selección de liebre (H) y una disminución de la selección de ciervo (S). Comparando los escenarios, se aprecia que el aprendizaje sin comunicación y la comunicación de acciones presentan comportamientos similares, ya que la frecuencia de selección de liebre se mantiene generalmente alrededor del 90 %, mientras que la selección de ciervo permanece en valores considerablemente inferiores.

Por el contrario, en el escenario de comunicación de observaciones se observa una diferencia significativa en el comportamiento: la frecuencia de selección de liebre se sitúa aproximadamente entre el 70 % y el 75 %, mientras que la selección de ciervo aumenta hasta valores próximos al 30-35 %, lo que sugiere que el intercambio de las recompensas del oponente influye en las preferencias de acción aprendidas.

Estos resultados muestran que la comunicación de observaciones produce un comportamiento más favorable a la selección individual de ciervo que los otros dos escenarios, pero, debido a que el juego Stag Hunt presenta dos equilibrios de Nash, \((S,S)\) y \((H,H)\), las frecuencias individuales no permiten determinar por sí solas cuál de ellos alcanzan los agentes. Para ello es necesario analizar los perfiles de acción conjunta y las métricas de convergencia.

![Evolución de la frecuencia de selección de acciones](results/baseline/stag_hunt/plots/stag_hunt_action_frequency_evolution.png)

#### 7.2.3. Tasa de convergencia

Observando la gráfica, se puede observar como los resultados vuelven a favorecer al escenario sin comunicación, destacando sobretodo la tasa de convergencia en el escenario de comunicación de observaciones, que es inferior  a los otros dos casos tanto respecto a la fase de entrenamiento como a la de evaluación. Esto, como en el juego del dilema del prisionero, sugiere que compartir información adicional no está facilitando necesariamente la convergencia de los agentes hacia un comportamiento estable. Además, la diferencia entre entrenamiento y evaluación vuelve a ser considerable, así que, como en el análisis de la gráfica del juego anterior, podría relacionarse con la eliminación de la exploración durante la evaluación, que permite observar las políticas aprendidas sin introducir nuevas acciones exploratorias.

![Tasa de convergencia](results/baseline/stag_hunt/plots/stag_hunt_convergence.png)

#### 7.2.4. Tiempo medio de convergencia

El escenario sin comunicación vuelve a presentar el menor tiempo de convergencia, pero seguido muy de cerca por los otros dos escenarios con comunicación. Se repite, por tanto, el patrón observado en el dilema del prisionero, en el que la comunicación no parece acelerar la convergencia de los agentes y, en particular, compartir observaciones parece dificultar ligeramente el aprendizaje. Y, al igual que el otro juego, los tiempos de evaluación son prácticamente inmediatos, lo que parece seguir indicando que las políticas aprendidas durante el entrenamiento mantienen un comportamiento estable desde las primeras rondas de evaluación, según el criterio utilizado.

![Tiempo medio de convergencia](results/baseline/stag_hunt/plots/stag_hunt_convergence_time.png)

#### 7.2.5. Distribución de perfiles de acción conjunta

La distribución de perfiles conjuntos muestra una diferencia clara entre (H,H) y el resto de combinaciones en todas las situaciones. Analizando cada uno de los escenarios, empezando con el que no hay comunicación entre los agentes se observa como hay una pequeña parte que los agentes han seleccionado respuestas asimétricas (H, S) y (S, H) y una mayor frecuencia que ha seleccionado (S, S), siempre mucho menor que (H, H). También se puede ver como el comportamiento es similar al juego del dilema del prisionero en el sentido en el que en la fase de evaluacion, en el escenario sin comunicación, se reduce la selección de acciones a (H, H) y (S, S), nunca llegan a no coincidir, lo que parece que sugiere que la comunicación de acciones no parece favorecer especialmente la coordinación hacia el equilibrio más eficiente. En el siguiente de los escenarios, la comunicación de acciones, se puede ver que el comportamiento es muy parecido al primero, tanto el aumento de (H, H) en fase de evaluación con respecto a la fase de entrenamiento como que la proporción del resto de perfil de acciones de mucho más baja comparada con la frecuencia de (H, H). En la última casuística de escenario, la comunicación de observaciones, de nuevo, vuelve a pasar un comportamiento parecido al del caso del juego anterior, hay un aumento de selección del perfil de acción (S, S), es decir, aumenta la frecuencia con la que los agentes son capaces de ponerse de acuerdo para elegir el ciervo ambos y, por lo tanto, parece que la comunicación de observaciones facilita parcialmente la coordinación hacia el equilibrio de Nash más eficiente de la caza del ciervo ya que la proporción de este perfil se mantiene constante durante la evaluación aunque se haya desactivado la opción de exploración de los agentes. Por lo tanto, a pesar de que (H,H) sigue siendo el perfil predominante, aumenta considerablemente la frecuencia de (S,S), que representa el equilibrio con mayor recompensa para ambos agentes.

![Distribución de perfiles de acción conjunta](results/baseline/stag_hunt/plots/stag_hunt_joint_action_distribution.png)

#### 7.2.6. Frecuencia de selección de los equilibrios de Nash

Como el juego que se está estudiando ahora mismo, la caza del ciervo, presenta dos equilibrios de Nash:

- (S,S), que proporciona una recompensa de 4 a cada agente.
- (H,H), que proporciona una recompensa de 2 a cada agente.

Como se puede ver en la gráfica de resultados, los agentes seleccionan con mayor frecuencia el equilibrio de la liebre que el del ciervo, lo cual es coherente con la tendencia observada en la frecuencia individual de acciones y refuerza la hipótesis de que los agentes priorizan la seguridad frente a la recompensa potencialmente mayor. Además, como ha sido comentado en la subsección anterior, en esta gráfica se puede seguir apreciando como la  comunicación de observaciones aumenta la selección individual del ciervo con respecto a las otras dos situaciones.

![Frecuencia de selección del equilibrio de Nash](results/baseline/stag_hunt/plots/stag_hunt_nash_equilibria.png)

#### 7.2.7. Estabilidad del comportamiento

Los tres escenarios presentan valores de estabilidad casi iguales durante el entrenamiento puesto que la diferencia que hay entre ellos es de 0.005 entre la variación de sus frecuencias de acción. Mientras tanto, en el caso de la fase de evaluación, los tres escenarios presentan una variación nula, lo que indica que las frecuencias de selección de acciones permanecen iguales entre las ventanas comparadas y, por lo tanto, aunque los agentes no siempre alcanzan el mismo equilibrio de Nash, sus políticas pueden llegar a ser muy estables. Es decir, un comportamiento estable no tiene por qué corresponder al equilibrio más eficiente del juego, que es este caso sería que ambos cazaran el ciervo, sino que puede estabilizarse alrededor de otro equilibrio, no tan lucrativo, en este caso seria el equilibrio de la liebre.

![Estabilidad del comportamiento](results/baseline/stag_hunt/plots/stag_hunt_policy_stability.png)

#### 7.2.8. Recompensas en entrenamiento y evaluación

Según los resultados obtenidos, la comunicación de observaciones durante la evaluación consigue la mayor recompensa media, aunque presenta una desviación considerable, seguido de la comunicación de observaciones durante el entrenamiento. Los escenarios sin comunicación quedan por debajo, mientras que la comunicación de acciones presenta recompensas similares durante entrenamiento y evaluación.

Este resultado vuelve a mostrar que la comunicación de observaciones puede tener efectos diferentes dependiendo del indicador utilizado, en el caso de la tasa y tiempo de convergencia no suele sobresalir pero, como se ha podido observar en las gráficas de frecuencia de selección de perfiles o el análisis de que equilibrios de Nash se alcanzan y con qué frecuencia, al subir la proporción de (S, S) consigue obtener recompensas medias más elevadas.

![Recompensas en entrenamiento y evaluación](results/baseline/stag_hunt/plots/stag_hunt_rewards.png)

## 8. Conclusiones

El trabajo ha permitido estudiar la influencia de la comunicación entre agentes en el aprendizaje por refuerzo multiagente mediante Independent Q-Learning, utilizando dos juegos matriciales, el juego del dilema del prisionero y el de la caza del cierzo, con estructuras estratégicas diferentes y tres situaciones comunicativas (sin comunicación, con comunicación de las acciones escogidas y con comunicación de recompensa individual ganada) para poder ver los diferentes efectos que tenían cada una de ellas. Los resultados obtenidos en este estudio muestran que los efectos de la comunicación no son uniformes y dependen tanto del juego como de la métrica utilizada para evaluar el aprendizaje, se explicarán con más profundidad en las próximas subsecciones.

### 8.1. La comunicación no mejora necesariamente el aprendizaje

En ambos juegos, el escenario sin comunicación obtiene los mejores resultados en tiempo y tasa de convergencia, pareciendo indicar que la incorporación de información adicional, especialmente mediante la comunicación de observaciones, parece dificultar el aprendizaje de los agentes independientes, siendo una posible explicación a este comportamiento que la comunicación aumenta el número de estados que deben aprender los agentes, lo que puede repartir las experiencias y dificultar la estimación de los valores Q.

Por tanto, disponer de más información no garantiza necesariamente un aprendizaje más rápido o una convergencia más frecuente.

### 8.2. La comunicación de observaciones presenta mayores dificultades de convergencia

Como se ha comentado en la primera conclusión, la tasa de convergencia y el tiempo que tarda en converger la comunicación de observaciones entre agentes es mayor, sin embargo, el gráfico de recompensas en entrenamiento y en evaluación indica que es el escenario donde más recompensas acumulan los agentes y esto puede ser debido a que aumentan la frecuencia de selección del perfil de acciones que devuelve la mayor recompensa, (C, C) en el caso del dilema del prisionero y (S, S) en el caso del juego de la caza del ciervo, demuestrando así que no existe una relación directa entre recompensa media y convergencia.

### 8.3. La evaluación muestra un comportamiento más estable

En los dos juegos, la evaluación presenta una mayor estabilidad del comportamiento y, en general, mejores tasas de convergencia, lo cual es coherente con el hecho de que los agentes dejan de explorar y utilizan las políticas aprendidas durante el entrenamiento. No obstante, se debe de tener en cuenta, que la estabilidad no implica necesariamente que los agentes hayan alcanzado el equilibrio más eficiente, puesto que pueden mantener una estrategia estable que corresponda a un equilibrio de menor recompensa, como se da en el juego de la caza del ciervo, la recompensa es mayor si ambos agentes eligen cazar el ciervo a la vez, sin embargo, suelen elegir cazar la liebre con más frecuencia.

### 8.4. Los agentes tienden a seleccionar los equilibrios más seguros o previsibles

Siguiendo la conclusión expuesta en la subsección anterior, ambos suelen ir a aquellos equilibrios que son más seguros o menos arriesgados. En el primer caso, el del dilema del prisionero predomina la defección, que conduce al único equilibrio de Nash, (D,D). Pero, se ve más claro en el segundo caso, donde existen dos equilibrios, o ambos cogen liebre o ambos cogen ciervo y, aunque es cierto que la recompensa es menor si ambos cogen la liebre, es la que representa el equilibrio seguro, indicando así que los agentes tienden a seleccionar estrategias que les permiten obtener resultados relativamente seguros cuando no tienen garantías de coordinación.

### 8.5. La comunicación puede modificar el rendimiento sin mejorar siempre la coordinación

Los resultados sugieren que compartir información puede modificar las recompensas obtenidas y las frecuencias de selección de acciones, pero no garantiza que los agentes coordinen sus decisiones hacia un equilibrio de Nash, como se puede ver mayoritariamente en el dilema del prisionero, donde el aumento de la cooperación individual no implica necesariamente un aumento equivalente de la cooperación mutua.

### 8.6. La comunicación de observaciones tiene efectos diferentes dependiendo del juego

En el dilema del prisionero, la comunicación de observaciones aumenta la cooperación individual, pero no se puede afirmar que favorezca en la misma medida la coordinación hacia (C,C) ya que como se ha podido ver en las gráficas de distribución de perfiles de acción conjunta se reparte entre (C, D) y (D, C). En cambio, en el otro caso, en la caza del ciervo aumenta tanto la selección individual del ciervo como la frecuencia de selección conjunta de esta acción, lo que puede sugerir que los efectos de la comunicación dependen de la estructura estratégica del juego y que la información adicional parece resultar especialmente útil cuando existe la posibilidad de coordinarse hacia un equilibrio de mayor recompensa.

### 8.7. Existe una diferencia entre modificar las preferencias individuales y mejorar la coordinación

Como se ha dicho en el 8.6, las gráficas de frecuencia individual y perfiles conjuntos permiten distinguir dos fenómenos:

- Los agentes pueden aumentar la frecuencia con la que seleccionan una determinada acción.
- Los agentes pueden aumentar la frecuencia con la que seleccionan esa acción simultáneamente.

En la caza del ciervo, la comunicación de observaciones parece mejorar ambos aspectos, sin embargo, en el dilema del prisionero, el incremento de cooperación individual no implica necesariamente un incremento equivalente de la cooperación mutua, demostrando así que en los sistemas multiagentes el comportamiento individual de cada agente no permite conocer por sí solo el grado de coordinación alcanzado.

### 8.8. La comunicación de observaciones favorece el equilibrio más eficiente en la caza del ciervo

El incremento de (S,S), que pasa de aproximadamente el 10 % sin comunicación a alrededor del 22-23 % con comunicación de observaciones, indica que compartir información adicional puede ayudar a los agentes a superar parcialmente el problema de coordinación característico de la caza del ciervo. A pesar de que (H,H) sigue siendo el perfil predominante, la comunicación de observaciones consigue aumentar considerablemente la frecuencia del equilibrio que proporciona mayores recompensas a ambos agentes.

Además, esta proporción se mantiene durante la evaluación, lo que sugiere que la tendencia aprendida se conserva una vez desactivada la exploración.

### 8.9. La comunicación de acciones y la comunicación de observaciones no tienen el mismo efecto

Los resultados muestran que no es suficiente con introducir comunicación entre agentes ya que el comportamiento de los agentes cambia dependiendo de qué información se comparte. En el caso de la comunicación de las acciones apenas se modifica la distribución de los perfiles conjuntos respecto al escenario sin comunicación, y, de manera contraria, en el caso de la comunicación de observaciones, la comunicación de observaciones presenta cambios más importantes, especialmente en la caza del ciervo, sugiriendo que los diferentes tipos de información intercambiada pueden tener efectos distintos sobre el aprendizaje y la coordinación.

### 8.10. La convergencia y la eficiencia estratégica son conceptos diferentes

Como ya ha sido comentado previamente, la comunicación de observaciones obtiene peores resultados en tiempo y tasa de convergencia, pero consigue aumentar considerablemente la frecuencia del equilibrio (S,S) en la caza del ciervo, lo cual puede significar que un algoritmo puede presentar mayores dificultades para alcanzar un comportamiento estable según el criterio utilizado y, aun así, aprender una política que conduzca con más frecuencia a un resultado conjunto eficiente, es decir, la convergencia mide la estabilidad del comportamiento según la definición experimental, pero no mide directamente la calidad estratégica del resultado alcanzado.

En conjunto, los resultados sugieren que la comunicación de observaciones puede aportar un beneficio estratégico en juegos donde la coordinación es fundamental, aunque esto no implique una mejora general de la velocidad o frecuencia de convergencia.

## 9. Limitaciones del estudio y trabajo futuro

El trabajo presenta algunas limitaciones que deben tenerse en cuenta al interpretar los resultados y que permiten plantear posibles líneas de investigación futura. En primer lugar, se utiliza Independent Q-Learning, por lo que cada agente aprende de manera independiente y no existe un mecanismo explícito de coordinación de políticas, a futuro, se podrían comparar los resultados obtenidos a partir de este algoritmo con otros métodos de aprendizaje por refuerzo multiagente que incorporen mecanismos de coordinación o aprendizaje conjunto.

Por otra parte, la comunicación se limita al intercambio de las acciones anteriores o las recompensas obtenidas por el oponente, sin estudiar otros tipos de mensajes ni mecanismos más complejos, se podría ampliar los escenarios de comunicación con los que se ha trabajado en este proyecto y analizar cómo influye en el aprendizaje y la coordinación. Asimismo, el análisis se centra en equilibrios de Nash en estrategias puras, por lo que sería interesante incorporar juegos con equilibrios en estrategias mixtas y estructuras estratégicas más complejas.

Con estas ampliaciones se podría profundizar en el papel de la comunicación como mecanismo para modificar el aprendizaje y favorecer la coordinación, así como comprender mejor su influencia en la convergencia hacia los equilibrios en sistemas multiagente.
