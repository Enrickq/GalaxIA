"""
Clasifica una o varias imágenes de galaxias con el modelo guardado (PyTorch).

Uso:
    python src/predecir.py data/galaxias/test/fusion/decals10_train_3644.jpg
    python src/predecir.py mi_galaxia.jpg otra.png --modelo modelos/mejor_desde_cero.pth

Igual que en los apuntes: se crea un modelo con la misma arquitectura (descrita en el
.json que acompaña a cada .pth), se cargan los pesos con load_state_dict y la imagen
pasa por las mismas transformaciones que el conjunto de validación.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.models import efficientnet_b0
from torchvision.transforms import v2

RAIZ = Path(__file__).resolve().parents[1]
RECORTE, TAM = 180, 128

# --- Las mismas arquitecturas que en el cuaderno ------------------------------------
ACTIVACION = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid}


def mlp(capas=(128,), activacion="sigmoid", dropout=0.0, n_clases=7):
    bloques, entrada = [nn.Flatten()], 3 * TAM * TAM
    for n in capas:
        bloques += [nn.Linear(entrada, n), ACTIVACION[activacion]()]
        if dropout:
            bloques.append(nn.Dropout(dropout))
        entrada = n
    return nn.Sequential(*bloques, nn.Linear(entrada, n_clases))


def cnn(filtros=(16, 32, 64), activacion="relu", bn=False, momentum_bn=0.1, gap=False, densa=128, dropout=0.0,
        n_clases=7):
    capas, canales, lado = [], 3, TAM
    for f in filtros:
        capas.append(nn.Conv2d(canales, f, kernel_size=3, padding=1, bias=not bn))
        if bn:
            capas.append(nn.BatchNorm2d(f, momentum=momentum_bn))
        capas += [ACTIVACION[activacion](), nn.MaxPool2d(2)]
        canales, lado = f, lado // 2
    if gap:
        capas += [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
        entrada = canales
    else:
        capas.append(nn.Flatten())
        entrada = canales * lado * lado
    if densa:
        capas += [nn.Linear(entrada, densa), ACTIVACION[activacion]()]
        entrada = densa
    if dropout:
        capas.append(nn.Dropout(dropout))
    return nn.Sequential(*capas, nn.Linear(entrada, n_clases))


class Congelada(nn.Module):
    def __init__(self, red):
        super().__init__()
        self.red = red

    def forward(self, x):
        return self.red(x)


def transfer(dropout=0.3, n_clases=7, **_):
    base = efficientnet_b0(weights=None).features
    return nn.Sequential(Congelada(base), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                         nn.Linear(1280, n_clases))


def transformaciones(imagenet: bool) -> v2.Compose:
    tam = 224 if imagenet else TAM
    t = [v2.ToImage(), v2.CenterCrop(RECORTE), v2.Resize((tam, tam), antialias=True),
         v2.ToDtype(torch.float32, scale=True)]
    if imagenet:
        t.append(v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
    return v2.Compose(t)


def main() -> None:
    ap = argparse.ArgumentParser(description="Clasificador de galaxias GalaxIA")
    ap.add_argument("imagenes", nargs="+", type=Path, help="ruta(s) de imagen (jpg, png...)")
    ap.add_argument("--modelo", type=Path, default=RAIZ / "modelos" / "mejor_modelo.pth")
    ap.add_argument("--top", type=int, default=3, help="cuántas clases mostrar")
    args = ap.parse_args()

    config = json.loads(args.modelo.with_suffix(".json").read_text(encoding="utf-8"))
    clases = config.pop("clases")
    tipo = config.pop("tipo")
    config.pop("pesos_imagenet", None)
    modelo = {"mlp": mlp, "cnn": cnn, "transfer": transfer}[tipo](**config, n_clases=len(clases))
    modelo.load_state_dict(torch.load(args.modelo, map_location="cpu"))
    modelo.eval()
    transform = transformaciones(imagenet=tipo == "transfer")

    for ruta in args.imagenes:
        # Las imágenes de Galaxy10 son de 256x256; cualquier otra se lleva a ese tamaño antes del recorte
        im = Image.open(ruta).convert("RGB").resize((256, 256), Image.BILINEAR)
        with torch.no_grad():
            probs = torch.softmax(modelo(transform(im).unsqueeze(0)), dim=1)[0]
        print(f"\n{ruta.name}")
        for i in probs.argsort(descending=True)[: args.top].tolist():
            print(f"  {clases[i]:<20} {probs[i]:6.1%}  {'█' * round(float(probs[i]) * 30)}")


if __name__ == "__main__":
    main()
