# OPERA stations with a 15-minute scan

An OPERA composite holds the sweeps of the last 10 minutes and comes every 5.
A radar that scans every 15 minutes is therefore in two composites out of
three. Vilnius (`ltvil`) was such a radar in December 2026:

| Slot | What the composite has around the radar |
|---|---|
| :05, :20, :35, :50 | the full new scan |
| :10, :40 | the same scan again |
| :25, :55 | the scan without its lowest sweep |
| :00, :15, :30, :45 | nothing from this radar |

Served as they come, these frames blink, and the optical flow between a full
and an empty frame is noise near the speed cap. The nowcast takes its
direction from the newest pair, so it is wrong too.

`LIBREWXR_OPERA_PERIODIC_REBUILD=true` rebuilds the frames between two scans
in the source, before the frame store. Motion tiles and the nowcast need no
change of their own. It is off by default; when off, the source requests and
serves exactly what it did before. The code is in
`sources/regional/europe/radar/opera/periodic.py`.

## Rules

- **Detection.** Each composite lists its stations (`how.nodes`). A station is
  periodic when, over the last hour, it is missing from every slot of one
  15-minute phase (at least three of them) and present in 75 % of the others.
  No station is named in the code. One that returns to a 5-minute scan is left
  alone as soon as it appears in a slot of the gap phase.
- **Area.** Pixels within 250 km that are nearer to the station than to any
  other working one, with a 20 km soft edge. All others keep their exact codes.
- **Frames.** The first composite after a scan is served as it came. The next
  two are rebuilt from the scans A and B around them, at 1/3 and 2/3 of the
  motion from A to B, blended as rain rates. A pixel is wet when scans of at
  least half the weight have rain there.
- **Newest frames.** B does not exist yet, so A is moved on along the previous
  motion. Such a frame is `RadarObservation.provisional`: the fetcher asks for
  it again, and once B arrives it is rebuilt. Its frame version grows by one,
  so its tile token changes once.
- **No new scan.** Rain is moved on for at most 20 minutes after the last scan;
  later slots show the composite as it came.
- **Motion ring.** The entry recorded with the provisional frame serves the
  revised one too, as for any late merge.

## Cost

The source keeps the 40 composites used last packed in memory (about 80 MB). Each
cycle downloads one product, as before. A restart also loads the hour before
the slots it needs (about 3.5 MB per product); a fetch waits for them up to 60 s,
then serves the frame as provisional. After a restart the slots of the last 30
minutes are asked for again, because they may have been provisional.

## Limits

A rebuilt frame is not a measurement: a shower that forms and ends between two
scans is not shown (it was not shown before either). Stations that are absent
all the time are not covered here; their area still reads as dry.
