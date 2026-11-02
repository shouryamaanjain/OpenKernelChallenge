# usage: sasssize.sh <so path inside container>
so=$1; cuobjdump -sass $so > /tmp/ss_$$.txt 2>/dev/null; echo "instr $(grep -cE '/\*[0-9a-f]{4,5}\*/' /tmp/ss_$$.txt) regs $(cuobjdump -res-usage $so 2>/dev/null | grep -oE 'REG:[0-9]+' | sort -u | tr '\n' ' ')"; rm -f /tmp/ss_$$.txt
