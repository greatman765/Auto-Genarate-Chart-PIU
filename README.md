# Auto Generate Chart PIU

Dev by GreatMan

Automatic Pump It Up ssc chart generator from MP3, OGG, and WAV audio files. Runs 100% offline with full support for Pump-Single from S8 to S23 and Co-op x2 for 2 players. Generate a chart, copy it into your game folder, and play right away.

## Requirements

- Windows 10 or 11
- Python 3.10 or newer, make sure to check Add Python to PATH during installation
- Required Python packages: numpy, scipy, librosa, soundfile, requests, torch, torchaudio

Install the dependencies once by opening Command Prompt or PowerShell inside the tool folder and running:

```
pip install -r requirements.txt
```

An internet connection is only needed while installing packages. After setup, chart generation runs 100% offline with no API key required.

## How to Use

1. Double-click CHAY_APP.bat to launch the app. The default interface language is English, and you can switch to Vietnamese in the top-right corner.
2. Click Browse next to Audio to select your song, then pick a difficulty such as S15, S18, S22, or switch to Co-op x2. The default settings are already tuned for most tracks.
3. Click GENERATE CHART and wait a few seconds. Once finished, you can click TIMELINE PREVIEW to inspect the full chart in your browser.
4. Open the output folder, copy the generated song folder, and paste it inside a Pack folder in your game, for example PumpSanity\Songs\CustomPack\SongName, not directly inside the Songs root folder. If FastLoad is enabled in PumpSanity, click Reload Songs in Options or delete Cache\index.cache so the game detects the new track. The ssc file already includes empty tags for banner, background, and preview video in case you want to add your own media later.

## Interface Options

- Auto BPM: enabled by default, automatically detects accurate song tempo including vocal tracks. Turn it off if you want to enter a custom BPM manually. For high difficulties from S20 to S23 on slow or half-time tracks, the tool automatically doubles the chart BPM while keeping exact 0ms sync so note density matches the selected level.
- Multi-BPM: off by default, turn on only for songs that genuinely change tempo mid-track.
- Auto Offset: enabled by default, automatically locks note timing to the first kick beat.
- Intro Beats: defaults to 16 beats and displays the equivalent length in seconds right next to the box. For songs where vocals start early, the tool automatically begins placing notes as soon as the singer starts instead of waiting for the full intro.
- Mode: choose Pump-Single from S8 to S23, or Co-op x2 for 2 players across 5 tiers from Chill to Boss.
- Style: defaults to automatic genre detection. Switch to EDM if you want denser and heavier charts.
- Beat Sync: defaults to DDC Neural Beat-Sync, which listens directly to the audio spectrum to match drums, vocals, rests, and drops. Keep this as default for most songs. Andamiro Pattern is an alternative mode built from classic arcade pattern blocks.
- Gimmick: defaults to Standard Andamiro with light arcade-style speed and visual effects. Choose Off for a clean chart with no gimmicks.
- Audio Listen: choose Fast (default) for quick harmonic and percussive audio analysis in a couple of seconds, or Deep to separate the track into drums, bass, vocals, and accompaniment before charting for stronger musical accuracy. Deep takes longer on CPU, and the first Deep run downloads the stem separator once and caches it locally for offline use.
- Beat Bounce: off by default. When enabled, standard gimmicks are disabled and the screen bounces lightly on strong bass and kick hits with 0ms sync drift.
- Speed Shift: off by default. Adds short slowdowns or speedups matching quiet and intense sections of the music.
- Marathon: off by default, available only in Andamiro Single mode. Generates continuous stamina runs with crossover hold-walk sections during rests.
- Drop Skills: pick which skills appear in Drop sections, or leave all unchecked for an automatic mix. You can combine multiple skills at once, including Run & Stair for smooth triangle and sweep streams, Drill & Jack for fast drills and clean jacks, Bracket & Jump for 1-foot brackets and varied jumps, Longnote for tap-under-hold and hold-walk chains, and Twist for crossovers and hip-turning streams. On S16 and above, heavy repeated bass hits also trigger 3-panel drop slams automatically.

Dev by GreatMan
