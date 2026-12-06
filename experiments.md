# Registro de experimentos

Todas las decisiones se toman con la **validación** (6 000 imágenes al azar del
train, semilla 42). El **test** se evalúa solo para la configuración final
(nota 23: «any data you use to make a choice stops being an unbiased estimate
of future performance»).

Máquina local: 20 núcleos, OpenJDK 27, `nice -n 19`. Los tiempos de Aura
pueden ser distintos. Regla acordada: el programa completo no debe pasar de
unos 3 minutos en local, para tener margen frente al límite de 10 minutos.

## Fase XOR (`test/XorTest.java`)

| # | Motivo | Configuración | Resultado | Conclusión |
|---|---|---|---|---|
| X1 | Comprobar que la red aprende | 2-2-1, sigmoide, online, ε = 0,5, 10 000 épocas, semilla 42 | Acierta los 4 ejemplos | El forward, el backward, el update y el bucle funcionan juntos |
| X2 | ¿Ha sido suerte con la semilla? | X1 con las semillas 0, 1, 2, 3 y 42 | Falla la semilla 2 (`xor 2`) | Con el mínimo teórico de neuronas, el descenso se atasca según el punto de partida |
| X3 | ¿Lento o atascado? | semilla 2, 100 000 épocas | Sigue fallando, E ≈ 0,25, y(1,0) ≈ y(1,1) ≈ 0,475 | Atascado: mínimo local o zona plana (slides 113 y 116). Más épocas no ayudan |
| X4 | ¿Ayudan más neuronas? | 2-3-1 y 2-4-1, las 5 semillas | 2-3-1: falla la 2. **2-4-1: las 5 aprenden** | Se adopta 2-4-1. Coherente con la slide 113 (redes pequeñas, más mínimos locales); es una observación, no un teorema |

## Fase Fashion-MNIST (`src/Main.java`)

Red base: 784-128-10, ReLU en la capa oculta, softmax y cross-entropy, He,
minibatch |T| = 64, barajado en cada época, semilla 42.

| # | Motivo | Cambio respecto al anterior | Validación | Tiempo | Conclusión |
|---|---|---|---|---|---|
| F1 | Primer entrenamiento: ¿aprende?, ¿cuánto tarda? | 10 épocas, ε = 0,01 fijo | 73,5 % → **85,6 %** (máx. 85,8 %) | 48,8 s | Aprende. La curva sube con altibajos (bajadas en las épocas 2, 5, 7 y 10) |
| F2 | Hipótesis tuya: ε demasiado alto (slide 123) | ε = 0,005 | 83,6 % → 86,4 % (**máx. 87,9 %** en la época 7) | 48,8 s | Aprende mucho más rápido. Pero baja de la época 7 a la 10 |
| F3 | Diagnóstico: ¿la bajada es sobreajuste? | F2 con 14 épocas, midiendo también la precisión en train | En las épocas 10 y 12 **bajan train y validación a la vez**; la diferencia es de solo 1–2 % | 106,7 s (por medir el train) | **No es sobreajuste, es oscilación** de SGD con ε fijo. Hipótesis de sobreajuste descartada con datos |
| F4 | Atacar la oscilación: bajar ε (slide 125, power scheduling) | ε(época) = ε₀ / (1 + época/s), ε₀ = 0,005, s = 5, 10 épocas | 83,6 % → **88,5 %**, curva más suave | 52,6 s (con los CSV) | Mejor y más estable. **Test evaluado una vez: 88,56 %** (train 90,19 %) |
| F5 | Ganar margen sobre el 88 %: la curva aún subía | 20 épocas, s = 10 | **89,2 %** en la época 20, todavía subiendo | 99,1 s | +0,7 puntos. Es la configuración actual de `Main.java`. Test no evaluado |
| F6 | ¿Ayuda una capa oculta mayor? | F5 con 784-256-10 | **89,5 %** (máx. 90,0 % en la época 19) | 215,0 s | +0,35 puntos a cambio de 2,2 veces más tiempo. **Pasa de la regla de 3 minutos**: no se adopta por ahora |

### Nota sobre el test

Después de F4 se miró el test (88,56 %), y eso motivó buscar más margen.
Desde entonces **no se ha vuelto a evaluar el test**: F5 y F6 se comparan
solo con la validación. El test se evaluará una única vez más, con la
configuración final.

| F7 | Acelerar la fase final, donde la curva sube despacio (slides 120–122) | F5 con momentum α = 0,9 y ε₀ = 0,0005 (paso efectivo ε₀/(1 − α) = 0,005, el mismo que F5) | 88,98 % (máx. **89,65 %** en la época 19) | 101,2 s | Prácticamente igual que F5 (89,18 % final): +0,5 en el máximo, −0,2 en la última época, y curva algo más irregular (bajada a 86,6 % en la época 9). **Con el mismo paso efectivo, el momentum no aporta una mejora clara aquí** |

Momentum implementado en `Network`: campo `deltaW` (Δw⃗⁽ᵗ⁻¹⁾, creado a 0 en el
constructor), `update(eps, alpha)` con la fórmula de la slide 122, y
`update(eps)` = `update(eps, 0)`. Comprobado con `test/MomentumTest.java`
(el primer paso es SGD normal; el segundo suma α·Δw⃗⁽⁰⁾).

### Decisión: configuración final = F7

Elegida por Alejandro con la validación: F5 y F7 están empatados dentro del
ruido (89,2 % frente a 89,0 % al final; 89,2 % frente a 89,7 % de máximo), y
el momentum no añade tiempo («sale gratis»). Configuración final: 784-128-10,
ReLU + softmax + cross-entropy, He, |T| = 64, 20 épocas, ε₀ = 0,0005 con
power scheduling (s = 10), momentum α = 0,9, semilla 42.

### Evaluación final (una sola vez, configuración F7)

Ejecutado con `bash run.sh` (local, `nice -n 19`), después de decidir la
configuración solo con la validación. No se ajusta nada más a partir de este
resultado.

| Conjunto | Precisión (evaluator/evaluate.py) |
|---|---|
| Validación (época 20) | 88,98 % |
| Train (60 000) | 92,33 % |
| **Test (10 000)** | **89,22 %** (requisito ≥ 88 %) |
| Tiempo total de `run.sh` | 102 s (límite 10 min) |

## Ajustes tras el correo del profesor (23 nov)

El correo dice que la evaluación automática se ejecutará también con «other
similar datasets», que habrá una revisión de código con un LLM (método y fugas
del test) y una consulta con Fixbot sobre el código.

| # | Motivo | Cambio | Comprobación | Resultado |
|---|---|---|---|---|
| A1 | `Main` tenía valores fijos de Fashion-MNIST (784 entradas, 10 clases, 6 000 de validación): con otro dataset podía romperse | `nIn = X[0].length`, `nClasses` = etiqueta máxima + 1, `nVal = X.length / 10`; la red y el vector d usan esos valores | Mismo programa con Fashion-MNIST, mirando solo la validación | **Idéntico a F7** (83,08 % en la época 1, 88,98 % en la 20): no cambia nada para Fashion-MNIST. Imprime `data: 60000 images, 784 inputs, 10 classes` |

| A2 | Comprobar que la red generaliza a «other similar datasets» y que A1 funciona con otros tamaños | `run.sh` **sin cambios** sobre otros datasets convertidos al mismo formato CSV, en una carpeta temporal fuera del proyecto. En estos datasets mirar el test no es trampa: no son los de la entrega y no se ajusta nada con ellos | Tabla de abajo | **Supera el 88 % en los tres**; el programa lee bien 196 entradas y 5 clases |

| Dataset | Lo que lee el programa | Validación (época 20) | Train | **Test** | Tiempo |
|---|---|---|---|---|---|
| MNIST (dígitos) | 60 000 × 784, 10 clases | 97,63 % | 99,70 % | **97,99 %** | 178 s |
| KMNIST (caracteres japoneses) | 60 000 × 784, 10 clases | 95,73 % | 99,57 % | **89,56 %** | 184 s |
| MNIST reducido a 14 × 14, clases 0–4 | 30 596 × 196, 5 clases | 98,79 % | — | **99,22 %** | 19 s |

Observaciones:
- **KMNIST**: la validación (95,7 %) promete mucho más que el test (89,6 %). La
  validación sale del mismo archivo que el train, y el test de KMNIST es
  conocido por ser más difícil y algo distinto. Lección para la defensa: la
  validación estima bien solo si se parece a lo que vendrá después. Aun así
  supera el 88 %, pero con un margen de 1,56 puntos.
- **Tiempo**: ese mismo día Fashion-MNIST tardó también **187 s** (frente a
  102 s otro día), con la misma precisión. La diferencia es de la máquina
  (recién reiniciada y con carga), no de los datasets. El tiempo real hay que
  medirlo en Aura; con 187 s sigue lejos de los 10 minutos.

## Pendiente
- Ejecutar `run.sh` en Aura y medir el tiempo real.
- Configuración final, y entonces una única evaluación del test.
