# Voice-guided recording of all 34 positions (Windows PowerShell).
# Needs SSH key login to the Pi (no password prompt) and csi_start.sh already run on the Pi.
# usage:  .\record_all.ps1 -Pi smit22jk@192.168.0.100
param([string]$Pi = "smit22jk@192.168.0.100")

Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voice.Rate = -1

# Randomised order: each zone appears at a different point in each round,
# so slow drift in the room can't line up with one zone.
$list = "empty_a","zone1_a","zone3_a","zone2_a","zone4_a",
        "zone4_b","zone2_b","empty_b","zone1_b","zone3_b",
        "zone3_c","zone1_c","zone4_c","empty_c","zone2_c",
        "zone2_d","empty_d","zone4_d","zone3_d","zone1_d",
        "zone1_e","zone4_e","zone2_e","zone3_e","empty_e",
        "grid01_a","grid02_a","grid03_a","grid04_a","grid05_a",
        "grid06_a","grid07_a","grid08_a","grid09_a"

$i = 0
foreach ($n in $list) {
  $i++
  $spot = $n.Split("_")[0]
  if ($spot -eq "empty") { $say = "empty. Go to the podium." }
  elseif ($spot -like "zone*") { $say = "zone " + $spot.Substring(4) + ". Go now." }
  else { $say = "grid " + [int]$spot.Substring(4) + ". Go now." }
  Write-Host "[$i/$($list.Count)] $n"
  $job = Start-Job -ScriptBlock { param($p, $f) ssh $p "./record.sh $f" } -ArgumentList $Pi, $n
  $voice.Speak("Next, $say")
  [console]::beep(800,300)
  Start-Sleep -Seconds 6
  $voice.Speak("Hold still")
  Wait-Job $job | Out-Null
  Receive-Job $job | Out-Host
  Remove-Job $job
  [console]::beep(1200,800)
  $voice.Speak("Done. You can move.")
}
$voice.Speak("All recordings finished")
