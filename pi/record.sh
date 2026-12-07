#!/bin/bash
# Record one 30 s CSI capture: ./record.sh zone1_a   ->  ~/zone1_a.pcap
echo "Get in position... starting in 10 s"
sleep 10
echo "RECORDING 30 s"
sudo timeout 30 tcpdump -i wlan0 dst port 5500 -w "$HOME/$1.pcap" -Z "$USER" -q
echo -e "\aDone: $1.pcap"
