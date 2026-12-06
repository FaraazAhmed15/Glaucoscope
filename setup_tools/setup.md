#### 1. Installing The Tools

## Setup MLflow, DVC, ruff, mypy, pre-commit and basic CI
pip install mlflow dvc ruff mypy pre-commit pytest

## freeze the dependency
pip freeze > requirements.txt


#### 2. Setup DVC
> dvc init                 [ for initialization]
> dvc add dataset          [ To Track Dataset  ]   => It creates dataset.dvc



#### 3. Setup ML FLow
file inside setup_tools/ml_flow_test.py
python3 setup_tools/ml_flow_test.py  > To Run
mlflow ui  > Start UI
command =>  mlflow ui --host 0.0.0.0 --port 5000
http://localhost:5000


#### 4. Setup Ruff
Created pyproject.toml inside setup_tools
ruff check .    > to Run
ruff check . --fix    > to Auto-Fix


#### 5. Setup MyPy


#### 6. ML Flow
python3 setup_tools/ml_flow_test.py
