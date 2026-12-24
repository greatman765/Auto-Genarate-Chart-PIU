# Auto Generate Chart PIU

A simple offline tool that turns your MP3, OGG, or WAV files into playable Pump It Up `.ssc` charts. It supports Single (S8–S23), Co-op x2 (10-panel, 2 players, 5 tiers), and long nonstop Marathon mixes (30 mins to 2+ hours). Just drop in a song, generate the chart, paste it into your game folder, and play.

Dev: GreatMan

## What you need
- Windows 10 or 11
- **Easy way:** Grab the `.exe` from **GitHub Releases** and just run it—no Python needed.
- **From source:** Install Python 3.10+ (remember to check **Add Python to PATH** during setup), then open CMD/PowerShell in the app folder and run:

```bash
pip install -r requirements.txt
```

*(Uses: `numpy`, `scipy`, `librosa`, `soundfile`, `requests`, `torch`, `torchaudio`)*

You only need internet to install the packages (or once if you try **Deep** mode for the first time so it can download and cache the stem separator). After that, everything runs offline with no API keys.

## How to use
1. Run `CHAY_APP.bat` (or `AutoGenerateChartPIU.exe`). It opens in English by default, and you can switch to Vietnamese at the top right.
2. Click **Browse** to pick your audio file (`MP3`, `OGG`, or `WAV`), pick a level (`S8–S23`), or switch Mode to `Co-op x2`. The defaults already work pretty well for most songs, so you don't really need to mess with them.
3. Hit **GENERATE CHART** and wait a few seconds. When it's done, click **TIMELINE PREVIEW** to check it in your browser (tracks over 15 minutes skip preview automatically so they export faster).
4. Go to the `output` folder, copy the generated song folder, and paste it inside a pack folder in your game (e.g. `PumpSanity\Songs\CustomPack\SongName`). Don't paste it directly into the root `Songs` folder or the game won't detect it.
   - If you're on PumpSanity with FastLoad on, click **Reload Songs** in Options (or delete `Cache\index.cache`).
   - The `.ssc` comes with empty `#BANNER:`, `#BACKGROUND:`, `#PREVIEWVID:`, and `#BGCHANGES:` tags ready in case you want to add your own media later.

## Settings
- **Auto BPM** *(default: On)*: Automatically detects BPM, even on vocal tracks. Turn it off if you already know the exact BPM and want to type it in. For slow or half-time tracks on S20–S23, it automatically doubles the chart BPM (keeping 0ms sync) so the density still matches the level.
- **Multi-BPM** *(default: Off)*: Only turn this on if the song actually changes tempo mid-track.
- **Auto Offset** *(default: On)*: Lines up the first beat straight to the real kick onset.
- **Intro Beats** *(default: 16)*: How many intro beats to skip (shows the exact seconds next to the box). If vocals come in early, notes automatically start as soon as the singing kicks in.
- **Mode**: Choose `Pump-Single (S8–S23)` or `Co-op x2` (2 players, 5 tiers from Chill to Boss).
- **Style** *(default: Auto from Audio)*: Guesses whether the track is Chill, K-Pop Vocal, or EDM Hardcore. Switch it to EDM manually if you want denser, heavier patterns.
- **Beat Sync** *(default: Rhythm Beat)*:
  - **Rhythm Beat**: Follows drums, bass drops, vocals, sustained notes, and rests directly for a more natural feel. Recommended for most songs.
  - **Andamiro Pattern**: Uses classic arcade-style pattern blocks instead.
- **Audio Listen** *(default: Fast)*:
  - **Fast**: Analyzes the track in a few seconds (automatically used for tracks over 10 minutes).
  - **Deep**: Separates drums, bass, vocals, and accompaniment before charting, which gives better accuracy on complex tracks. Takes longer on CPU (capped around 70% so your PC doesn't freeze) and caches the model locally on the first run for offline use.
- **Gimmick** *(default: Standard Andamiro)*: Arcade-style speed, scroll, and light visual gimmicks. Set to `Off` if you just want a clean, pure chart.
- **Beat Bounce** *(default: Off)*: Replaces standard gimmicks with a subtle screen pulse synced to kicks, bass, and drops with zero timing drift.
- **Speed Shift** *(default: Off)*: Adds brief slowdowns/speedups matching calm and high-energy parts of the song.
- **Marathon** *(default: Off)*: For Pump-Single (works on both Rhythm Beat and Andamiro Pattern). Builds stamina-focused runs scaled to your chosen level and handles nonstop tracks from 30 minutes to 2+ hours.
- **Drop Skills** *(unchecked = auto MIX)*: Pick which patterns show up during Drops while keeping intros and verses clean for warming up. You can combine multiple skills:
  - **Run & Stair**: Smooth triangle, sweep, and stair runs through the center panel.
  - **Drill & Jack**: Crisp 6–8 note drills and clean jacks.
  - **Bracket & Jump**: One-foot brackets through center and varied jumps.
  - **Longnote**: Tap-under-hold and continuous hold-walk chains.
  - **Twist**: Crossovers and hip-turning twist streams.
  - *(On S16+, repeated heavy bass drops will also trigger 3-panel drop slams automatically.)*
