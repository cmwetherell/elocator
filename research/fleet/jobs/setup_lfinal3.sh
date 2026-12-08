/opt/el/venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
cd /tmp
if [ "$(uname -m)" = "x86_64" ]; then F=stockfish-linux-x86-64-universal; else F=stockfish-linux-arm64-universal; fi
curl -sSL -o sf.tgz https://github.com/official-stockfish/Stockfish/releases/download/sf_19/$F.tar.gz
tar xzf sf.tgz && install -m 755 /tmp/stockfish/$F /opt/el/stockfish && rm -rf sf.tgz /tmp/stockfish
printf 'uci\nquit\n' | /opt/el/stockfish | head -1
mkdir -p /opt/el/final && tar xf /opt/el/work/inputs/final_model.tar -C /opt/el/final && rm /opt/el/work/inputs/final_model.tar
cd /opt/el/work/inputs
zstd -dq lichess_all_fens.txt.zst
split -l 20000 -d -a 5 lichess_all_fens.txt part_
rm lichess_all_fens.txt lichess_all_fens.txt.zst
ls | wc -l
ELOCATOR_STOCKFISH=/opt/el/stockfish /opt/el/venv/bin/python -c "import sys; sys.path.insert(0,'/opt/el/final/src'); from elocator.v2.scorer import Scorer, verify_artifacts; verify_artifacts('/opt/el/final/src/elocator/api/model/v2'); s=Scorer(model_dir='/opt/el/final/src/elocator/api/model/v2', threads=1, sf_procs=1); print('artifacts ok', s.score(['rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1']))"
