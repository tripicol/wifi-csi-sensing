import socket, sys, time
# Broadcast so the AP sends every packet as a simple single-stream 20 MHz frame.
# The Pi's single antenna cannot decode the AP's multi-stream (MIMO) unicast frames,
# so unicast traffic gave only ~14 usable CSI packets/s; broadcast gives ~110/s.
# usage: python3 traffic.py [ignored] [rate]
rate = float(sys.argv[2]) if len(sys.argv) > 2 else 100
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
data = b"x" * 200
gap = 1.0 / rate
print(f"Broadcasting {rate:.0f} pkt/s")
while True:
    s.sendto(data, ("255.255.255.255", 5001))
    time.sleep(gap)
