/opt/el/venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
mkdir -p /opt/el/final && tar xf /opt/el/work/inputs/final_model.tar -C /opt/el/final && rm /opt/el/work/inputs/final_model.tar
cd /opt/el/work/inputs
zstd -dq lichess_all_fens.txt.zst
split -l 20000 -d -a 5 lichess_all_fens.txt part_
rm lichess_all_fens.txt lichess_all_fens.txt.zst
ls | wc -l
/opt/el/venv/bin/python -c "import sys; sys.path.insert(0,'/opt/el/final/src'); from elocator.v2.scorer import Scorer, verify_artifacts; verify_artifacts('/opt/el/final/src/elocator/api/model/v2'); print('artifacts ok')"
