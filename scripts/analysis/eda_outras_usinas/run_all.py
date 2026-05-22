#!/usr/bin/env python3
"""Run the full EDA suite for every CSV in data/OUTRAS_USINAS."""

from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path

import pandas as pd

import analisar_padroes_temporais_pm25
import auditar_cobertura_temporal_e_lacunas
import descrever_distribuicao_poluentes
import gerar_dashboard_metricas_pm25
import rastrear_correlacoes_pm25
from shared import (
    DEFAULT_INPUT_DIR,
    DEFAULT_OUTPUT_ROOT,
    common_arg_parser,
    ensure_dir,
    list_skipped_without_pm25,
    list_station_files,
    write_csv,
)


SUMMARY_PATH_NAME = "EDA_OUTRAS_USINAS_SUMMARY.md"


EDA_STEPS = [
    (
        "cobertura_temporal_e_lacunas",
        "Audita periodo, cobertura por variavel e lacunas longas de PM2.5.",
        auditar_cobertura_temporal_e_lacunas.run,
    ),
    (
        "distribuicao_poluentes",
        "Calcula estatisticas descritivas e histogramas de PM2.5/PM10.",
        descrever_distribuicao_poluentes.run,
    ),
    (
        "padroes_temporais_pm25",
        "Resume perfis horario, semanal e mensal de PM2.5.",
        analisar_padroes_temporais_pm25.run,
    ),
    (
        "correlacoes_pm25",
        "Rastreia correlacoes de Pearson/Spearman entre PM2.5 e variaveis disponiveis.",
        rastrear_correlacoes_pm25.run,
    ),
    (
        "dashboard_metricas_pm25",
        "Gera CSVs de ranking/previsibilidade no dataset completo, contexto multivariavel e dashboard Plotly consolidado.",
        gerar_dashboard_metricas_pm25.run,
    ),
]

GENERATED_DIRS = [
    "cobertura_temporal_e_lacunas",
    "distribuicao_poluentes",
    "padroes_temporais_pm25",
    "correlacoes_pm25",
    "metricas",
    "dashboard",
]
GENERATED_FILES = [
    "EDA_OUTRAS_USINAS_SUMMARY.md",
    "execucao_manifesto.csv",
]


def _format_pct(value: float) -> str:
    if pd.isna(value):
        return "NA"
    return f"{float(value):.1f}%"


def _markdown_table(df: pd.DataFrame, columns: list[str], max_rows: int = 12) -> list[str]:
    if df.empty:
        return ["_Sem registros._"]
    subset = df.loc[:, columns].head(max_rows).copy()
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in subset.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.2f}" if pd.notna(value) else "NA")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def build_summary(
    output_root: Path,
    input_dir: Path,
    station_count: int,
    skipped_without_pm25_count: int,
    step_outputs: list[dict[str, object]],
) -> Path:
    coverage_path = output_root / "cobertura_temporal_e_lacunas" / "estacao_cobertura_temporal_resumo.csv"
    gaps_path = output_root / "cobertura_temporal_e_lacunas" / "estacao_pm25_lacunas_maiores_24h.csv"
    dist_path = output_root / "distribuicao_poluentes" / "estacao_poluente_estatisticas.csv"
    corr_path = output_root / "correlacoes_pm25" / "estacao_pm25_correlacoes.csv"
    ranking_path = output_root / "metricas" / "usina_pm25_resumo_ranking.csv"
    context_path = output_root / "metricas" / "usina_contexto_variaveis.csv"
    context_detail_path = output_root / "metricas" / "usina_contexto_variaveis_detalhado.csv"

    coverage = pd.read_csv(coverage_path) if coverage_path.exists() else pd.DataFrame()
    gaps = pd.read_csv(gaps_path) if gaps_path.exists() else pd.DataFrame()
    dist = pd.read_csv(dist_path) if dist_path.exists() else pd.DataFrame()
    corr = pd.read_csv(corr_path) if corr_path.exists() else pd.DataFrame()
    ranking = pd.read_csv(ranking_path) if ranking_path.exists() else pd.DataFrame()
    context = pd.read_csv(context_path) if context_path.exists() else pd.DataFrame()
    context_detail = pd.read_csv(context_detail_path) if context_detail_path.exists() else pd.DataFrame()

    lines: list[str] = [
        "# EDA OUTRAS_USINAS",
        "",
        f"- Gerado em: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"- Entrada: `{input_dir}`",
        f"- Estacoes/usinas processadas com PM2.5: {station_count}",
        f"- CSVs ignorados por falta de PM2.5 valido: {skipped_without_pm25_count}",
        f"- Saida raiz: `{output_root}`",
        "- PNGs estaticos por estacao: desativados por padrao; use `--make-static-plots` se precisar deles.",
        "",
        "## Scripts executados",
        "",
    ]
    for step in step_outputs:
        lines.append(f"- `{step['script']}`: {step['descricao']}")

    if not coverage.empty:
        coverage["pm25_cobertura_pct"] = pd.to_numeric(coverage["pm25_cobertura_pct"], errors="coerce")
        with_any_pm25 = int((coverage["pm25_horas_observadas"] > 0).sum())
        high_coverage = int((coverage["pm25_cobertura_pct"] >= 80).sum())
        medium_coverage = int((coverage["pm25_cobertura_pct"] >= 50).sum())
        no_pm25 = int((coverage["pm25_horas_observadas"] == 0).sum())
        lines.extend(
            [
                "",
                "## Leitura rapida de PM2.5",
                "",
                f"- Com algum PM2.5 observado: {with_any_pm25}/{station_count}",
                f"- Cobertura PM2.5 >= 80%: {high_coverage}/{station_count}",
                f"- Cobertura PM2.5 >= 50%: {medium_coverage}/{station_count}",
                f"- Sem PM2.5 observado: {no_pm25}/{station_count}",
                "",
                "### Maiores coberturas de PM2.5",
                "",
            ]
        )
        top = coverage.sort_values("pm25_cobertura_pct", ascending=False).copy()
        top["pm25_cobertura_pct"] = top["pm25_cobertura_pct"].map(lambda value: _format_pct(value))
        lines.extend(
            _markdown_table(
                top,
                ["usina_slug", "municipio", "estacao", "pm25_cobertura_pct", "pm25_horas_observadas"],
                max_rows=15,
            )
        )

        lines.extend(["", "### Maiores lacunas de PM2.5", ""])
        if not gaps.empty:
            gaps["duracao_dias"] = pd.to_numeric(gaps["duracao_dias"], errors="coerce")
            top_gaps = gaps.sort_values("duracao_dias", ascending=False)
            lines.extend(
                _markdown_table(
                    top_gaps,
                    ["usina_slug", "municipio", "estacao", "inicio_lacuna", "fim_lacuna", "duracao_dias"],
                    max_rows=15,
                )
            )
        else:
            lines.append("_Nenhuma lacuna de PM2.5 >= 24h registrada._")

    if not dist.empty:
        pm25_dist = dist[dist["variavel"] == "PM2.5"].copy()
        pm25_dist["horas_observadas"] = pd.to_numeric(pm25_dist["horas_observadas"], errors="coerce")
        pm25_dist["p95"] = pd.to_numeric(pm25_dist["p95"], errors="coerce")
        lines.extend(["", "### Maiores p95 de PM2.5", ""])
        top_p95 = pm25_dist[pm25_dist["horas_observadas"] > 0].sort_values("p95", ascending=False)
        lines.extend(_markdown_table(top_p95, ["usina_slug", "municipio", "estacao", "horas_observadas", "p95"], max_rows=15))

    if not corr.empty:
        corr["abs_correlacao_pearson"] = pd.to_numeric(corr["abs_correlacao_pearson"], errors="coerce")
        lines.extend(["", "### Correlacoes absolutas mais fortes com PM2.5", ""])
        top_corr = corr.dropna(subset=["abs_correlacao_pearson"]).sort_values("abs_correlacao_pearson", ascending=False)
        lines.extend(
            _markdown_table(
                top_corr,
                ["usina_slug", "variavel", "pares_validos", "correlacao_pearson", "correlacao_spearman"],
                max_rows=15,
            )
        )

    if not context.empty and not context_detail.empty:
        for col in [
            "pares_validos_pm25",
            "cobertura_pares_pct",
            "abs_correlacao_pearson_pm25",
            "score_utilidade_variavel",
        ]:
            context_detail[col] = pd.to_numeric(context_detail[col], errors="coerce")
        valid_context_detail = context_detail[context_detail["pares_validos_pm25"] >= 30].copy()
        variable_summary = (
            valid_context_detail.groupby(["categoria_variavel", "variavel"], dropna=False)
            .agg(
                usinas_com_pares=("usina_slug", "nunique"),
                cobertura_pares_mediana_pct=("cobertura_pares_pct", "median"),
                abs_correlacao_mediana=("abs_correlacao_pearson_pm25", "median"),
                score_utilidade_mediano=("score_utilidade_variavel", "median"),
            )
            .reset_index()
        )
        variable_summary = variable_summary.sort_values(
            ["score_utilidade_mediano", "usinas_com_pares"],
            ascending=False,
        )
        lines.extend(
            [
                "",
                "## Analise compacta com outras variaveis",
                "",
                "- O score PM2.5 puro continua sendo a referencia principal.",
                "- `score_previsibilidade_pm25_pm10` aplica 10% de ajuste pelo contexto PM10.",
                "- `score_previsibilidade_multivariavel` aplica 15% de ajuste por PM10, outros poluentes e meteorologia.",
                "- A utilidade de cada variavel combina cobertura pareada com PM2.5 e correlacao absoluta com PM2.5 no dataset completo de cada usina.",
                "",
                "### Variaveis auxiliares com maior utilidade mediana",
                "",
            ]
        )
        lines.extend(
            _markdown_table(
                variable_summary,
                [
                    "categoria_variavel",
                    "variavel",
                    "usinas_com_pares",
                    "cobertura_pares_mediana_pct",
                    "abs_correlacao_mediana",
                    "score_utilidade_mediano",
                ],
                max_rows=12,
            )
        )

    if not ranking.empty:
        ranking["score_previsibilidade_pm25"] = pd.to_numeric(ranking["score_previsibilidade_pm25"], errors="coerce")
        for col in [
            "score_previsibilidade_pm25_pm10",
            "score_previsibilidade_multivariavel",
            "score_contexto_variaveis",
            "score_pm10_contexto",
            "pm10_cobertura_pares_pct",
            "pm10_abs_correlacao_pm25",
            "media_abs_correlacao_auxiliar_ponderada",
            "horas_pm25_validas_dataset",
            "cobertura_pm25_dataset_pct",
            "horas_observadas",
        ]:
            if col in ranking.columns:
                ranking[col] = pd.to_numeric(ranking[col], errors="coerce")
        ranking["picos_ge_threshold_pct"] = pd.to_numeric(ranking["picos_ge_threshold_pct"], errors="coerce")
        ranking["split_balance_penalty"] = pd.to_numeric(ranking["split_balance_penalty"], errors="coerce")
        pm10_table_cols = [
            "rank_previsibilidade_pm25_pm10",
            "usina_slug",
            "score_previsibilidade_pm25_pm10",
            "score_previsibilidade_pm25",
            "score_pm10_contexto",
            "pm10_cobertura_pares_pct",
            "pm10_abs_correlacao_pm25",
        ]
        if set(pm10_table_cols).issubset(ranking.columns):
            lines.extend(["", "### Top por PM2.5 + PM10", ""])
            lines.extend(
                _markdown_table(
                    ranking.sort_values("rank_previsibilidade_pm25_pm10"),
                    pm10_table_cols,
                    max_rows=12,
                )
            )
        multi_table_cols = [
            "rank_previsibilidade_multivariavel",
            "usina_slug",
            "score_previsibilidade_multivariavel",
            "score_previsibilidade_pm25",
            "score_contexto_variaveis",
            "variaveis_auxiliares_cobertura_ge50",
            "media_abs_correlacao_auxiliar_ponderada",
        ]
        if set(multi_table_cols).issubset(ranking.columns):
            lines.extend(["", "### Top por score multivariavel", ""])
            lines.extend(
                _markdown_table(
                    ranking.sort_values("rank_previsibilidade_multivariavel"),
                    multi_table_cols,
                    max_rows=12,
                )
            )
        lines.extend(["", "## Ranking consolidado para escolha de usina", ""])
        lines.extend(
            _markdown_table(
                ranking.sort_values("rank_previsibilidade_pm25"),
                [
                    "rank_previsibilidade_pm25",
                    "usina_slug",
                    "score_previsibilidade_pm25",
                    "classe_analise",
                    "cobertura_pct",
                    "picos_ge_threshold_pct",
                    "split_balance_penalty",
                ],
                max_rows=15,
            )
        )

    lines.extend(
        [
            "",
            "## Artefatos principais",
            "",
            "- `cobertura_temporal_e_lacunas/estacao_cobertura_temporal_resumo.csv`",
            "- `cobertura_temporal_e_lacunas/estacao_variavel_cobertura.csv`",
            "- `cobertura_temporal_e_lacunas/estacao_pm25_lacunas_maiores_24h.csv`",
            "- `distribuicao_poluentes/estacao_poluente_estatisticas.csv`",
            "- `padroes_temporais_pm25/estacao_pm25_perfil_horario.csv`",
            "- `padroes_temporais_pm25/estacao_pm25_perfil_semanal.csv`",
            "- `padroes_temporais_pm25/estacao_pm25_perfil_mensal.csv`",
            "- `correlacoes_pm25/estacao_pm25_correlacoes.csv`",
            "- `metricas/usina_pm25_resumo_ranking.csv`",
            "- `metricas/usina_pm25_metricas_por_split.csv`",
            "- `metricas/usina_pm25_equilibrio_splits.csv`",
            "- `metricas/usina_contexto_variaveis.csv`",
            "- `metricas/usina_contexto_variaveis_detalhado.csv`",
            "- `metricas/usina_pm25_top_picos.csv`",
            "- `metricas/usina_pm25_continuidade_dataset.csv`",
            "- `dashboard/eda_pm25_outras_usinas.html`",
            "",
        ]
    )

    summary_path = output_root / SUMMARY_PATH_NAME
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path


def clean_generated_outputs(output_root: Path) -> None:
    """Remove only known generated artifacts from this EDA suite."""
    for dirname in GENERATED_DIRS:
        path = output_root / dirname
        if path.exists():
            shutil.rmtree(path)
    for filename in GENERATED_FILES:
        path = output_root / filename
        if path.exists():
            path.unlink()


def run_all(
    input_dir: Path = DEFAULT_INPUT_DIR,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    station_glob: str = "*.csv",
    max_stations: int | None = None,
    make_static_plots: bool = False,
    clean_output: bool = True,
) -> Path:
    output_root = ensure_dir(output_root)
    if clean_output:
        clean_generated_outputs(output_root)
    station_count = len(list_station_files(input_dir, station_glob))
    skipped_without_pm25_count = len(list_skipped_without_pm25(input_dir, station_glob))
    if max_stations is not None:
        station_count = min(station_count, max_stations)

    manifest_rows = []
    for step_name, description, step_run in EDA_STEPS:
        print(f"\n== Rodando {step_name} ==", flush=True)
        outputs = step_run(input_dir, output_root, station_glob, max_stations, make_static_plots)
        manifest_rows.append(
            {
                "script": step_name,
                "descricao": description,
                "artefatos": ";".join(str(path.relative_to(output_root)) for path in outputs.values()),
            }
        )

    write_csv(pd.DataFrame(manifest_rows), output_root / "execucao_manifesto.csv")
    return build_summary(output_root, input_dir, station_count, skipped_without_pm25_count, manifest_rows)


def main() -> None:
    parser = common_arg_parser("Roda todos os EDAs organizados para data/OUTRAS_USINAS.")
    parser.add_argument(
        "--no-clean-output",
        action="store_true",
        help="Nao remove artefatos antigos desta EDA antes de gerar os novos.",
    )
    args = parser.parse_args()
    summary_path = run_all(
        args.input_dir,
        args.output_root,
        args.station_glob,
        args.max_stations,
        args.make_static_plots,
        not args.no_clean_output,
    )
    print(f"\nResumo consolidado: {summary_path}")


if __name__ == "__main__":
    main()
