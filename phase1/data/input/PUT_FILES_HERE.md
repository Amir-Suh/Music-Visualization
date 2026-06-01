# Drop test inputs here

Put **one `.mp3`** and **one `.txt`** here — any filename works (the orchestrator auto-detects
the single audio + lyrics file; this `.md` is ignored):

- a `.mp3` — a short clip with **clear lead vocals**.
- a `.txt` — the plain-text lyrics for that clip (one lyric line per text line is ideal).

If you keep several `.mp3`/`.txt` files here, choose one with `-Song <path>` / `-Lyrics <path>`.

Keep the clip short (~15–60 s) for fast iteration. Generated outputs land in a per-song
folder `../out/<song-filename>/` (e.g. `../out/Humpty-Dumpty/overlay.png`), so each run is
kept separately and songs never overwrite each other.
