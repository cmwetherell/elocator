cd /opt/el/work/inputs
zstd -dq lichess_fens.txt.zst
split -l 100000 -d -a 5 lichess_fens.txt part_
rm lichess_fens.txt lichess_fens.txt.zst
ls | wc -l
