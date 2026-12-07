#!/bin/bash
# Put the Pi's Wi-Fi into CSI capture mode and start the broadcast traffic.
# usage: ./csi_start.sh <laptop-ip>   (the IP is ignored by the broadcast traffic.py, kept for compatibility)
#
# PARAMS comes from makecsiparams for YOUR AP. Regenerate it with:
#   ~/nexmon/patches/bcm43455c0/7_45_189/nexmon_csi/utils/makecsiparams/makecsiparams -c 36/80 -C 1 -N 1 -m <AP 5 GHz MAC>
# (channel 36, 80 MHz, core 1, spatial stream 1, only frames from the AP's MAC)
PARAMS="KuABEQAAAQDolPaRSx8AAAAAAAAAAAAAAAAAAAAAAAAAAA=="

sudo rfkill unblock wifi
sudo nmcli device set wlan0 managed no
sudo ip link set wlan0 up
sleep 1
nexutil -s500 -b -l34 -v"$PARAMS"
nexutil -m1
nexutil -m
pkill -f traffic.py
nohup python3 ~/traffic.py "$1" > /dev/null 2>&1 &
echo "Traffic started. Test with: sudo tcpdump -i wlan0 dst port 5500 -c 20"
