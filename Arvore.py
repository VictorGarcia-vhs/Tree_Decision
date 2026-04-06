"""
Modelo de Árvore de Decisão (critério de entropia / ganho de informação)
para recomendação de lentes de contato — pandas + scikit-learn.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

COLUNAS = ["idade", "diagnostico", "astigmatismo", "taxa lacrimal", "tipo de lente"]

DATA = [
    ["infantil", "miopia", "não", "reduzida", "nenhuma"],
    ["infantil", "miopia", "sim", "normal", "gelatinosa"],
    ["infantil", "hipermetropia", "não", "normal", "gelatinosa"],
    ["infantil", "hipermetropia", "sim", "normal", "dura"],
    ["adolescente", "miopia", "não", "reduzida", "gelatinosa"],
    ["adolescente", "miopia", "sim", "reduzida", "nenhuma"],
    ["adolescente", "miopia", "não", "normal", "dura"],
    ["adolescente", "hipermetropia", "não", "reduzida", "gelatinosa"],
    ["adolescente", "hipermetropia", "sim", "normal", "dura"],
    ["adulto", "miopia", "não", "normal", "gelatinosa"],
    ["adulto", "miopia", "sim", "normal", "dura"],
    ["adulto", "miopia", "sim", "normal", "gelatinosa"],
    ["adulto", "hipermetropia", "não", "reduzida", "nenhuma"],
    ["adulto", "hipermetropia", "sim", "normal", "gelatinosa"],
    ["adulto", "hipermetropia", "não", "normal", "gelatinosa"],
]

FEATURE_COLS = ["idade", "diagnostico", "astigmatismo", "taxa lacrimal"]
TARGET_COL = "tipo de lente"


def main() -> None:
    df = pd.DataFrame(DATA, columns=COLUNAS)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    encoders_x: dict[str, LabelEncoder] = {}
    X_num = np.zeros((len(X), len(FEATURE_COLS)), dtype=np.int64)
    for j, col in enumerate(FEATURE_COLS):
        le = LabelEncoder()
        X_num[:, j] = le.fit_transform(X[col])
        encoders_x[col] = le

    le_y = LabelEncoder()
    y_num = le_y.fit_transform(y)

    clf = DecisionTreeClassifier(criterion="entropy", random_state=42)
    clf.fit(X_num, y_num)

    fig, ax = plt.subplots(figsize=(18, 10))
    plot_tree(
        clf,
        feature_names=FEATURE_COLS,
        class_names=le_y.classes_,
        filled=True,
        rounded=True,
        ax=ax,
    )
    plt.tight_layout()
    if matplotlib.get_backend().lower() == "agg":
        out_png = Path(__file__).with_name("arvore_decisao.png")
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        print(f"Árvore salva em: {out_png.resolve()}")
    else:
        plt.show()

    # Exemplo: adulto, miopia, não, normal
    novo = pd.DataFrame(
        [
            {
                "idade": "adulto",
                "diagnostico": "miopia",
                "astigmatismo": "não",
                "taxa lacrimal": "normal",
            }
        ]
    )
    X_novo = np.column_stack(
        [encoders_x[col].transform(novo[col]) for col in FEATURE_COLS]
    )
    pred = clf.predict(X_novo)
    classe_prevista = le_y.inverse_transform(pred)[0]

    print("Predição para novo paciente (adulto, miopia, não, taxa lacrimal normal):")
    print(f"  Classe prevista (tipo de lente): {classe_prevista!r}")


if __name__ == "__main__":
    main()
