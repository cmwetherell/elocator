cd /opt/el/work/inputs && tar xzf relabelall_chunks.tgz && rm relabelall_chunks.tgz && ls | wc -l
cd /tmp
if [ "$(uname -m)" = "x86_64" ]; then F=stockfish-linux-x86-64-universal; else F=stockfish-linux-arm64-universal; fi
curl -sSL -o sf.tgz https://github.com/official-stockfish/Stockfish/releases/download/sf_19/$F.tar.gz
tar xzf sf.tgz
install -m 755 /tmp/stockfish/$F /opt/el/stockfish
printf 'uci\nquit\n' | /opt/el/stockfish | head -1
