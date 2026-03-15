
from pathlib import Path
from math import erf, sqrt

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "dataset_habitos_saludables.csv"
OUTPUT_DIR = BASE_DIR / "salidas_graficos"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 11


def cargar_datos(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    if "nivel_estres" in df.columns and "estres_nivel" not in df.columns:
        df["estres_nivel"] = df["nivel_estres"]

    if "pantallas_horas" in df.columns and "uso_pantallas_horas" not in df.columns:
        df["uso_pantallas_horas"] = df["pantallas_horas"]

    if "agua_litros" in df.columns and "consumo_agua_litros" not in df.columns:
        df["consumo_agua_litros"] = df["agua_litros"]

    if "actividad_fisica_regular" not in df.columns and "actividad_fisica_dias" in df.columns:
        df["actividad_fisica_regular"] = np.where(df["actividad_fisica_dias"] >= 3, "Sí", "No")

    return df


def guardar_tabla(df: pd.DataFrame, nombre_archivo: str) -> None:
    df.to_csv(OUTPUT_DIR / nombre_archivo, index=False, encoding="utf-8-sig")


def grafico_histograma_horas_sueno(df: pd.DataFrame) -> None:
    plt.figure()
    plt.hist(df["horas_sueno"].dropna(), bins=10, edgecolor="black")
    plt.title("Distribución de horas de sueño")
    plt.xlabel("Horas de sueño")
    plt.ylabel("Frecuencia")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_histograma_horas_sueno.png", dpi=300)
    plt.close()


def grafico_barras_alimentacion(df: pd.DataFrame) -> None:
    conteo = df["alimentacion_calidad"].value_counts().sort_index()
    plt.figure()
    plt.bar(conteo.index.astype(str), conteo.values)
    plt.title("Calidad de alimentación")
    plt.xlabel("Categoría")
    plt.ylabel("Cantidad de estudiantes")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_barras_alimentacion.png", dpi=300)
    plt.close()


def grafico_barras_bienestar(df: pd.DataFrame) -> None:
    conteo = df["bienestar"].value_counts().sort_index()
    plt.figure()
    plt.bar(conteo.index.astype(str), conteo.values)
    plt.title("Bienestar percibido")
    plt.xlabel("Categoría")
    plt.ylabel("Cantidad de estudiantes")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_barras_bienestar.png", dpi=300)
    plt.close()


def grafico_boxplot_sueno_bienestar(df: pd.DataFrame) -> None:
    categorias_base = ["Malo", "Regular", "Bueno"]
    presentes = set(df["bienestar"].dropna().astype(str))
    categorias = [c for c in categorias_base if c in presentes]
    if not categorias:
        categorias = sorted(df["bienestar"].dropna().astype(str).unique().tolist())

    grupos = [df.loc[df["bienestar"].astype(str) == cat, "horas_sueno"].dropna() for cat in categorias]
    plt.figure()
    plt.boxplot(grupos, labels=categorias)
    plt.title("Horas de sueño según bienestar percibido")
    plt.xlabel("Bienestar")
    plt.ylabel("Horas de sueño")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_boxplot_sueno_bienestar.png", dpi=300)
    plt.close()


def grafico_tlc(df: pd.DataFrame, variable: str = "horas_sueno", n_muestra: int = 30, repeticiones: int = 1000) -> None:
    datos = df[variable].dropna().to_numpy()
    medias = []

    rng = np.random.default_rng(42)
    for _ in range(repeticiones):
        muestra = rng.choice(datos, size=n_muestra, replace=True)
        medias.append(np.mean(muestra))

    medias = np.array(medias)
    guardar_tabla(pd.DataFrame({"media_muestral": medias}), "05_medias_muestrales_tlc.csv")

    plt.figure()
    plt.hist(medias, bins=25, edgecolor="black")
    plt.title(f"Distribución muestral de la media ({variable}, n={n_muestra})")
    plt.xlabel("Media muestral")
    plt.ylabel("Frecuencia")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "05_histograma_tlc.png", dpi=300)
    plt.close()


def tabla_estadisticos_descriptivos(df: pd.DataFrame) -> None:
    columnas = [c for c in [
        "edad",
        "horas_sueno",
        "actividad_fisica_dias",
        "consumo_agua_litros",
        "uso_pantallas_horas",
        "estres_nivel",
    ] if c in df.columns]

    resumen = df[columnas].describe().T.reset_index().rename(columns={"index": "variable"})
    guardar_tabla(resumen, "06_estadisticos_descriptivos.csv")


def intervalo_confianza_media(serie: pd.Series, nivel_confianza: float):
    datos = serie.dropna().to_numpy()
    n = len(datos)
    media = float(np.mean(datos))
    s = float(np.std(datos, ddof=1))

    z_dict = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
    z = z_dict[nivel_confianza]
    error = z * (s / np.sqrt(n))

    return media, media - error, media + error


def tabla_intervalos_confianza(df: pd.DataFrame) -> None:
    filas = []
    variables_objetivo = [v for v in ["horas_sueno", "actividad_fisica_dias"] if v in df.columns]

    for variable in variables_objetivo:
        for nivel in [0.90, 0.95, 0.99]:
            media, li, ls = intervalo_confianza_media(df[variable], nivel)
            filas.append({
                "variable": variable,
                "nivel_confianza": f"{int(nivel * 100)}%",
                "media_muestral": round(media, 4),
                "limite_inferior": round(li, 4),
                "limite_superior": round(ls, 4),
                "ancho_intervalo": round(ls - li, 4),
            })

    tabla_ic = pd.DataFrame(filas)
    guardar_tabla(tabla_ic, "07_intervalos_confianza.csv")


def tabla_probabilidades_basicas(df: pd.DataFrame) -> None:
    A = df["horas_sueno"] < 6
    B = df["actividad_fisica_dias"] >= 3

    tabla = pd.DataFrame([
        {"evento": "P(A): duerme menos de 6 horas", "valor": round(A.mean(), 4)},
        {"evento": "P(B): actividad física >= 3 días", "valor": round(B.mean(), 4)},
        {"evento": "P(A ∩ B)", "valor": round((A & B).mean(), 4)},
        {"evento": "P(A ∪ B)", "valor": round((A | B).mean(), 4)},
        {"evento": "P(Aᶜ)", "valor": round((~A).mean(), 4)},
    ])
    guardar_tabla(tabla, "08_probabilidades_basicas.csv")


def tabla_prueba_media(df: pd.DataFrame, mu0: float = 7.0) -> None:
    x = df["horas_sueno"].dropna().to_numpy()
    n = len(x)
    media = float(np.mean(x))
    s = float(np.std(x, ddof=1))
    z = (media - mu0) / (s / np.sqrt(n))
    p_value = 0.5 * (1 + erf(z / sqrt(2)))  # unilateral izquierda

    tabla = pd.DataFrame([{
        "hipotesis_nula": "H0: mu = 7",
        "hipotesis_alternativa": "H1: mu < 7",
        "media_muestral": round(media, 4),
        "mu_hipotetica": mu0,
        "estadistico_z": round(z, 4),
        "valor_p": round(p_value, 6),
        "decision_alpha_0_05": "Rechazar H0" if p_value < 0.05 else "No rechazar H0",
    }])

    guardar_tabla(tabla, "09_test_hipotesis_media.csv")


def tabla_prueba_proporcion(df: pd.DataFrame, p0: float = 0.50) -> None:
    prop = (df["actividad_fisica_regular"].astype(str).str.lower().isin(["sí", "si", "yes", "true"])).mean()
    n = len(df)
    z = (prop - p0) / np.sqrt((p0 * (1 - p0)) / n)
    cdf = 0.5 * (1 + erf(z / sqrt(2)))
    p_value = 1 - cdf  # unilateral derecha

    tabla = pd.DataFrame([{
        "hipotesis_nula": "H0: p = 0.50",
        "hipotesis_alternativa": "H1: p > 0.50",
        "proporcion_muestral": round(prop, 4),
        "proporcion_hipotetica": p0,
        "estadistico_z": round(z, 4),
        "valor_p": round(p_value, 6),
        "decision_alpha_0_05": "Rechazar H0" if p_value < 0.05 else "No rechazar H0",
    }])

    guardar_tabla(tabla, "10_test_hipotesis_proporcion.csv")


def grafico_intervalos_confianza() -> None:
    tabla_ic = pd.read_csv(OUTPUT_DIR / "07_intervalos_confianza.csv")
    tabla_hs = tabla_ic[tabla_ic["variable"] == "horas_sueno"].copy()

    x = np.arange(len(tabla_hs))
    medias = tabla_hs["media_muestral"].to_numpy()
    li = tabla_hs["limite_inferior"].to_numpy()
    ls = tabla_hs["limite_superior"].to_numpy()
    errores = np.vstack([medias - li, ls - medias])

    plt.figure()
    plt.errorbar(x, medias, yerr=errores, fmt="o", capsize=5)
    plt.xticks(x, tabla_hs["nivel_confianza"].tolist())
    plt.title("Intervalos de confianza para la media de horas de sueño")
    plt.xlabel("Nivel de confianza")
    plt.ylabel("Horas de sueño")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "11_intervalos_confianza_horas_sueno.png", dpi=300)
    plt.close()


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo {CSV_PATH.name}. Coloca el CSV en la misma carpeta que este script."
        )

    df = cargar_datos(CSV_PATH)

    grafico_histograma_horas_sueno(df)
    grafico_barras_alimentacion(df)
    grafico_barras_bienestar(df)
    grafico_boxplot_sueno_bienestar(df)
    grafico_tlc(df, variable="horas_sueno", n_muestra=30, repeticiones=1000)

    tabla_estadisticos_descriptivos(df)
    tabla_intervalos_confianza(df)
    tabla_probabilidades_basicas(df)
    tabla_prueba_media(df, mu0=7.0)
    tabla_prueba_proporcion(df, p0=0.50)
    grafico_intervalos_confianza()

    print("Proceso finalizado.")
    print(f"Revisa la carpeta: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
