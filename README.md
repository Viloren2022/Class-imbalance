# Коррекция дисбаланса классов и порог решения в диагностике отказов

Код и результаты НИР 3 (Гарифуллин М. Ж., МФТИ). Проверяется, нужна ли коррекция дисбаланса классов, если порог классификации уже подобран под цену ложной тревоги и пропущенного отказа.

## Состав

- `PROTOCOL.md` – протокол расширенной серии: гипотеза H2, граница 10%, факторы, правило решения. Записан до запуска, дополнения отмечены в конце.
- `src/run_extended.py` – разбиения, предобработка, обучение 7 моделей в 5 режимах, сохранение вероятностей.
- `src/analyze.py` – порог, стоимость, бутстрэп, проверка H2, процедура выбора режима.
- `src/stability.py` – H1: G, D и S для семи моделей.
- `src/confirm.py` – подтверждающая серия C-MAPSS и Azure PdM, процедуры версий 1 и 2, нулевой опыт.
- `src/procedure.py`, `src/procedure3.py`, `src/run_v3.py`, `src/v3_summary.py` – правила выбора режима, версии 2 и 3.
- `src/compare_rules.py` – сравнение версии 3 с простыми правилами (минимум с запасом, постоянный метод).
- `src/sensitivity_rul0.py` – C-MAPSS без строк последнего цикла двигателя.
- `src/diagnose.py` – цена неточного выбора порога.
- `tools/check_refs.py`, `tools/references.txt` – сверка 54 источников с Crossref и DataCite.
- `results/` – итоговые таблицы всех серий.
- `data/` – AI4I 2020, Scania APS, AI4I-PMDI, C-MAPSS (`cmapss/`), Azure PdM (`azure/`).
- `stage1/` – первый этап: 24 конфигурации, проверка H1, контроль AI4I-PMDI. Описание в `stage1/README.md`.

## Запуск

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/run_extended.py --dataset AI4I --repeats $(seq 0 19)
python src/run_extended.py --dataset Scania --repeats $(seq 0 4)
python src/analyze.py
python src/stability.py
python src/run_extended.py --dataset CMAPSS --repeats $(seq 0 9)
python src/run_extended.py --dataset Azure --repeats $(seq 0 9)
# нулевой опыт
python src/run_extended.py --dataset AI4I --null --models rf xgb lgbm cat --repeats $(seq 0 19) --out-dir results/null
python src/run_extended.py --dataset Scania --null --models rf xgb lgbm cat --repeats 0 1 --out-dir results/null
python src/run_extended.py --dataset CMAPSS --null --models rf xgb lgbm cat --repeats 0 1 2 3 --out-dir results/null
python src/run_extended.py --dataset Azure --null --models rf xgb lgbm cat --repeats 0 1 2 3 --out-dir results/null
python src/confirm.py && python src/diagnose.py
for d in AI4I Scania CMAPSS Azure; do python src/run_v3.py --dataset $d --mode null; python src/run_v3.py --dataset $d --mode raw; done
python src/v3_summary.py
python src/compare_rules.py && python src/sensitivity_rul0.py
```

Для `src/stability.py` и `src/procedure3.py` нужен компилятор gcc.

Полный расчет занимает около 4 часов в двух процессах на двух ядрах. Вероятности сохраняются в `results/raw` и `results/null` и в репозиторий не входят: скрипты анализа требуют предварительного запуска `run_extended.py`.

Проверка исполняемости: `python src/run_extended.py --dataset AI4I --repeats 0 --out-dir smoke`.

Первый этап без обучения: `cd stage1 && python verify_saved_results.py`. Для полного повтора первого этапа добавьте `--data-dir ../data`; версии библиотек указаны в `stage1/requirements.txt`.

## Основные файлы результатов

| Файл | Содержание |
|---|---|
| `summary.csv` | AP, стоимость, FP и FN по 70 конфигурациям |
| `delta_AP.csv` | изменение AP, интервалы с поправкой Нэдо – Бенжио, p по Холму |
| `pooled_excess.csv` | сводное превышение стоимости R, проверка H2 |
| `relative_excess.csv` | R по моделям и соотношениям цен |
| `threshold_effect.csv` | снижение стоимости от подбора порога |
| `policy_summary.csv`, `policy_compare.csv` | процедура и простые стратегии |
| `H2_decision.json`, `H2_confirm_decision.json` | решение по H2 на AI4I и Scania и на новых наборах |
| `H1_effects.csv`, `H1_stability.csv` | G, D, S и их разности |
| `new_*.csv` | результаты подтверждающей серии |
| `procedure_cost.csv`, `procedure_risk.csv`, `null_*.csv` | версии 1 и 2 процедуры, риск, нулевой опыт |
| `v3_summary.csv` | версия 3: уровни, стоимость, риск |
| `rule_compare.csv`, `rule_null.csv` | версия 3 и простые правила, ложные решения |
| `sensitivity_rul0.csv` | R на C-MAPSS без строк последнего цикла |

## Ограничения

На новых наборах H2 по заранее заданному правилу не подтверждена: условие выполнено на C-MAPSS и нарушено на Azure PdM. Оба набора имитационные. Версия 3 процедуры создана после просмотра новых наборов и независимо не проверена. Цены 10 и 500 официально заданы только для Scania APS.

## Источники данных

- AI4I 2020: DOI 10.24432/C5HS5C
- APS Failure at Scania Trucks: DOI 10.24432/C51S51
- AI4I-PMDI: DOI 10.6084/m9.figshare.24718428.v1
- C-MAPSS: NASA, копия https://github.com/edwardzjl/CMAPSSData
- Azure PdM: копия https://github.com/ashishpatel26/Predictive_Maintenance_using_Machine-Learning_Microsoft_Casestudy
