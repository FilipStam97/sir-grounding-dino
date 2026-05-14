# sir-grounding-dino

## init virtual env
py -3.12 -m venv .venv

## activate virtual env
.venv\Scripts\activate


## install from requirements
pip install -r requirements.txt

## deactivate env
deactivate


## Grounding DINO installation (be sure to install transformers < v5 ideally 4)

git clone https://github.com/IDEA-Research/GroundingDINO.git

cd GroundingDINO/

python -m pip install -e . --no-build-isolation

### weights

mkdir weights
cd weights
wget -q https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
cd ..

For widnows:

Invoke-WebRequest "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth" -OutFile "groundingdino_swint_ogc.pth"


## Run app in dev mode
pip install "fastapi[standard]"

fastapi dev main.py
