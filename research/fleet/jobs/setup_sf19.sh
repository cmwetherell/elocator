cd /tmp
curl -sSL -o sf.tgz https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-arm64-universal.tar.gz
tar xzf sf.tgz
install -m 755 /tmp/stockfish/stockfish-linux-arm64-universal /opt/el/stockfish
printf 'uci\nquit\n' | /opt/el/stockfish | head -1
