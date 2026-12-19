# P1 Studio 6.2.0

Run both exercises in one local browser window on Windows. The illustrated example uses fictional values. It needs no camera, model or training.

## Update from 6.0 or 6.1

Close the old P1 command window and tab. Double-click **C:\P1\Update P1 Studio.cmd** while online. Type **Y** and press Enter to install 6.2.0. If the OpenCV check fails, type **Y** again to enable face detection. The new tab opens after that check. Use **Start P1 Studio.cmd** for later launches.

The older launcher checks only the virtual environment. If it prints an OpenCV warning, wait for P1 Studio's detector check below it. The app also checks its own OpenCV folder. No separate pip command is needed.

## Start on Windows

1. Close older P1 command windows. Keep your existing Python environment and trusted local checkpoint in place.
2. Open [Setup-P1.cmd](./Setup-P1.cmd) on GitHub, choose **Download raw file**, then run the saved file once. You can inspect it before running it. Setup contacts GitHub to retrieve the pinned app files, verifies their hashes and installs them in versioned folders under `C:\P1\P1_App`. It leaves your notebooks, data, model and earlier apps alone. Review the version and type **Y** when prompted.
3. For later starts double-click **C:\P1\Start P1 Studio.cmd**. Keep that window open. If the browser does not open automatically, use the 127.0.0.1 address printed there. Press Ctrl+C in that window to quit.
4. Wait for **Epoch 5 ready**. Choose **Camera** and **Start camera**, or **Video file** and **Choose video**. Both results use the same frame. Use **Photo** or **Single portrait** for a still photo or a manual face box. A completed video keeps the last sampled frame visible until the view is cleared or changed.

The Windows environment is expected at `C:\P1\.venv\Scripts\python.exe`. NumPy and Pillow are needed for the local server. Predictions require TensorFlow with Keras and the matching two-output grayscale checkpoint at `C:\P1\P1_private_baseline_v1\training\epoch_005.keras`. Only use a checkpoint you trust. Automatic face detection also needs OpenCV and its frontal-face cascade. P1 checks the detector by actually running it. If this fails on standard x64 Windows Python, the command window offers to install a pinned OpenCV wheel from PyPI. This optional download is about 41 MB. It checks the file hash and tests the detector before enabling it. The package lives under `C:\P1\P1_App`. It does not change the virtual environment, NumPy, TensorFlow or the model. No checkpoint, dataset, personal photos or real visit records are included.

If automatic detection is unavailable, the app opens **Manual framing**. Choose a photo, video or camera and position the box around a single face. Check the framing before interpreting the estimate. A manually selected region does not verify that it contains a face. Automatic visit counting stays paused. Expand **Enable automatic visit counts** for details on what failed. Reopen the launcher to try the optional installation again.

To try the illustrated example separately, save [index.html](./app/index.html) as a raw HTML file and open it in a browser. A standalone HTML file has no access to the local model.

## Portraits and visits in 6.2

- **Single portrait** accepts a photo, camera or video. A still photo shows one estimate. For video or camera, give the face a moment to settle. Use **Recheck** for another subject, especially with a manual box. You can freeze a frame and review an uncertain hair result.
- **Task 1** uses the unrounded age. Between 20 and 30 inclusive, the exercise maps short hair to Male and long hair to Female. Otherwise the original model label stays unchanged. The hair check compares colours around the crown, follows the sides at several scales and waits for at least three agreeing observations on video. Poor lighting, covered or tied hair, background colours, clothing and tight framing may produce a wrong or unclear result. These labels are exercise conventions and cannot establish gender identity.
- **Task 2** uses a temporary visit number for each track. Two consecutive detections set its time. The app normally locks a reading after five usable samples, about one second at four samples per second. It considers up to eight frames, preferring clearer views. For short visits it can use fewer readings. It takes the middle age from an odd-sized selection and preserves the original model label from that same frame. Only an unrounded estimate strictly above 60 counts as senior. Hair has no effect on the log.
- **Check age** flags limited evidence, large age swings or disagreement about an age boundary. A later sustained disagreement also flags a locked estimate for review. The model can substantially underestimate older ages. A steady number can still be wrong. Avoid using the estimates for eligibility or access decisions.
- **Movement and turns** use smoothed boxes, motion and coarse clothing colours. When the detector misses a face the box disappears. A confirmed visit stays open for up to five seconds for a plausible return. The in-frame count may temporarily drop. A new session starts with fresh temporary IDs. Fast movement, crossings, long gaps, similar clothes or a different person entering the same position can split or merge visits. Eight faces can be sampled at once. A camera sampling gap over five seconds interrupts the log for review.
- **After playback**, review the log. Use **Exclude** only for a verified extra row, or **Restore** to undo it. The table shows the latest 75 matching rows. **Save CSV** writes the included rows for the selected filter to `C:\P1\P1_private_visits`. Each export creates a separate file. Save before clearing or leaving. Camera visits use the PC clock. A video uses offsets unless you enter its local recording start before choosing it. Each clip gets its own start time and uses the initial time zone offset.
- **Example** uses fictional readings. At 24 years with short hair the Task 1 output is Male and the visit log retains Female. Changing the first example from 60 to 60.01 should raise the senior count from one to two.

Use consented footage only. Processing uses the local loopback connection. Tracking cues stay in working memory during a session. The app does not save photos, videos or face templates. Keep exported CSVs private.

## Check on your PC

Try a short recording of three consenting people. Have one turn away for three seconds after the initial lock and return close to the same place. Check that three confirmed visits remain and the same ID returns. Compare the saved CSV with the on-screen log. Try a separate empty clip and verify zero visits. Check difficult clips manually before using any results.

## Update and verify

Close P1 and open **C:\P1\Update P1 Studio.cmd** when you want to check GitHub for a new release. It verifies the repository ID and owner, then reads one commit from main. Review the displayed commit before accepting a newer version. The updater checks all three app files against the release manifest before switching versions. Previous installations remain on disk. A failed download leaves the previous selection intact. Normal starts do not contact GitHub. The optional detector download needs an internet connection.

The offline tests use artificial inputs, weights and a mock download service. They need Python with NumPy and Pillow, plus Node.js for the JavaScript tests. Run from a source checkout.

```text
python -I -B tests/check.py -v
node tests/rules.cjs
```

These checks do not measure live camera performance or model accuracy. Check your camera, actual local model, file playback and exports on the target PC.
