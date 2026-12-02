# ♻️ EcoClasificador: detección multietiqueta de residuos con una CNN

Una red neuronal convolucional que mira una foto y dice **todos** los tipos de residuo que aparecen, no solo uno.

| Antes (multiclase) | Ahora (multietiqueta) |
|---|---|
| Una foto → **una** clase | Una foto → **todas** las clases presentes |
| Softmax + entropía cruzada | Sigmoid + entropía cruzada binaria |
| `argmax` | probabilidad ≥ umbral por clase |

**Clases:** Cartón · Vidrio · Metal · Papel · Plástico · Otros

**Integrantes:** Kaner Andrés Cuentas Molina, Ramiro Andrés Iseda Payares y Luis Miguel Oñate Oñate.
Universidad Nacional de Colombia, Sede La Paz. Redes Neuronales, 2026.

---

## Resultados (1000 imágenes de prueba que la red nunca vio)

| Métrica | Valor |
|---|---|
| F1 micro / macro | **0,929 / 0,929** |
| Precisión / Recall (macro) | 0,929 / 0,931 |
| ROC-AUC macro | **0,985** |
| mAP macro | 0,980 |
| Coincidencia exacta (todas las etiquetas bien) | 0,751 |
| Hamming loss | 0,060 |
| Accuracy en fotos de un solo objeto | **93,2 %** |

| Clase | Precisión | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Cartón | 0,959 | 0,932 | 0,945 | 0,992 |
| Otros | 0,928 | 0,946 | 0,937 | 0,990 |
| Papel | 0,922 | 0,943 | 0,933 | 0,982 |
| Metal | 0,880 | 0,972 | 0,924 | 0,987 |
| Plástico | 0,940 | 0,902 | 0,921 | 0,980 |
| Vidrio | 0,944 | 0,889 | 0,915 | 0,981 |

Todas las figuras están en [`resultados/`](resultados/): curvas de entrenamiento, matrices de confusión, curvas ROC y PR, y ejemplos.

![Curvas ROC](resultados/03_curvas_roc.png)

---

## Cómo funciona

1. **Datos:** [TrashNet](https://github.com/garythung/trashnet), 2527 fotos con un objeto cada una. Se divide 70/15/15 **por foto** y después se generan **mosaicos 2×2** con 2 a 4 clases distintas. La etiqueta multietiqueta sale sola.
2. **Modelo:** CNN **ResNet18** preentrenada en ImageNet, con una capa de salida nueva de 6 neuronas con sigmoid.
3. **Entrenamiento en dos fases:**
   - Fase 1: solo la cabeza, 3 épocas, lr 1e-3.
   - Fase 2: ajuste fino de toda la red, hasta 20 épocas, lr 1e-4.
   - AdamW, scheduler coseno, parada temprana y un umbral óptimo por clase.
4. **Detector**, con dos modos:
   - **Basura esparcida** (fondo liso): separa cada objeto del fondo, lo recorta y lo clasifica. Da un recuadro exacto por objeto.
   - **Imagen completa** (fotos naturales): clasifica toda la foto y usa **Grad-CAM** para mostrar dónde mira la red.

## Archivos

| Archivo | Qué es |
|---|---|
| [`EcoClasificador_Multietiqueta.ipynb`](EcoClasificador_Multietiqueta.ipynb) | Entrenamiento y todas las métricas. Guarda el modelo `eco_multietiqueta.pt` |
| [`Probar_Modelo.ipynb`](Probar_Modelo.ipynb) | Carga el modelo y lo prueba con imágenes externas (carpeta `imagenes_prueba/`), más la interfaz Gradio |
| [`resultados/`](resultados/) | Figuras y métricas (`metricas_test.json`, `metricas_por_clase.csv`) |

## Cómo ejecutarlo

```bash
pip install torch torchvision scikit-learn scipy matplotlib pillow gradio
```

1. **Entrenar:** abrir `EcoClasificador_Multietiqueta.ipynb` y ejecutar todo. Descarga TrashNet sola. Tarda unos 12 minutos en una GPU RTX A2000. También funciona en Google Colab con GPU.
2. **Probar:** abrir `Probar_Modelo.ipynb` y ejecutar todo. La última celda abre la interfaz web para subir fotos.

## Créditos

- Dataset: G. Thung y M. Yang, *TrashNet* (2016).
- K. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
- R. Selvaraju et al., *Grad-CAM*, ICCV 2017.
