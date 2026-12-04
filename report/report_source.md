# Measuring Heart Rate from an Optical Sensor and a Smartphone Camera

MPHY0058 Introduction to Programming in Biomedical Engineering, Group Coursework (Signal and Image Processing)

Group 30. Members and GitHub usernames: Chengze Du (@dcz66614); Zhengyao Luo (@Zhengyao779); Zhengkang Shi (@dawson0412); Quanchen Shi (@Shi333ly); Harry Zhang (@And0RR).

GitHub repository: https://github.com/dcz66614/MPHY0058_Heart_Rate_Project

## 1. Introduction

Photoplethysmography (PPG) is an optical method for measuring blood volume changes in the microvascular bed of tissue. A light source illuminates the skin, and a photodetector records how much light is transmitted or reflected. Each time the heart ejects blood, arterial volume in the tissue rises briefly, so more light is absorbed and the detected intensity falls. The recorded signal therefore consists of a pulsatile (AC) component at the cardiac frequency superimposed on a much larger, slowly varying (DC) component determined by tissue, venous blood and the light source (Allen, 2007). The method dates back to Hertzman's finger plethysmograph in the 1930s (Hertzman, 1937). It is now the basis of the pulse oximeter and of the heart-rate sensor in almost every smartwatch (Tamura et al., 2014).

A smartphone already has both parts of a reflectance PPG sensor: the LED flash is the light source and the camera is the detector. When a fingertip covers the lens with the flash on, the mean brightness of each frame follows the pulse. Jonathan and Leahy (2010) and Scully et al. (2012) showed that heart rate (HR) can be extracted from such videos. Remote, non-contact methods have also been developed using ambient light and the face (Verkruysse et al., 2008; de Haan and Jeanne, 2013). Smartphones are cheap and widely owned, so this could bring basic vital-sign monitoring to low-resource settings. Clinical validation studies, though, report that the accuracy of camera-based HR apps varies (Coppetti et al., 2017), and optical sensors are known to be sensitive to motion and skin properties (Bent et al., 2020).

In this coursework, we wrote Python code to estimate HR from (1) a 30 s optical finger-sensor recording and (2) a 62 s smartphone video of a fingertip. Both problems go through the same processing pipeline. A Fast Fourier Transform (FFT) gives the main estimate, and a separate beat detector in the time domain checks it.

## 2. Methods

### 2.1 Software and project structure

All code is in one Jupyter notebook (`heart_rate_analysis.ipynb`), written in VS Code using Python 3.12, NumPy (Harris et al., 2020), SciPy (Virtanen et al., 2020), pandas, Matplotlib and OpenCV (Bradski, 2000). The repository contains a `data/` folder for input files, a `figures/` folder for every figure in this report (saved by the notebook) and a `results/` folder for generated datasets and result tables. Because the video exceeds GitHub's 100 MB file limit, it is excluded from version control via `.gitignore`. The per-frame values extracted from it are saved in `results/video_frame_means.csv`, so the analysis can be re-run without the video file.

### 2.2 Shared processing pipeline

Both signals go through the same functions (Table 1), so any difference between the two results comes from the data and not from the code. Each step is described below, with the reason we chose it.

[[TABLE1]]

**Uniform resampling.** The FFT assumes equally spaced samples. The sensor timestamps vary slightly (33.37 ± 0.40 ms), and the phone video was recorded at a variable frame rate (frame intervals of 33.3–35.0 ms). Both signals are therefore linearly interpolated onto a uniform time grid at their median sampling rate of about 30 Hz. This is well above the Nyquist rate: a heart rate of 180 bpm corresponds to 3 Hz and requires a sampling rate above 6 Hz.

**Band-pass filtering.** Both raw signals contain slow baseline drift in addition to the pulse (Figures 1 and 4). We apply a 4th-order Butterworth band-pass filter with a passband of 0.67 to 3.0 Hz (40–180 bpm), covering resting and moderately raised adult heart rates. We apply it with `scipy.signal.sosfiltfilt`. Running the filter forwards and then backwards cancels its phase delay, so the beats are not shifted in time. Second-order sections avoid the rounding problems that a high-order filter can have when it is written as a single transfer function.

**FFT spectrum.** The filtered signal is linearly detrended, multiplied by a Hann window and zero-padded to at least eight times its length before computing the spectrum with `numpy.fft.rfft`. The window reduces spectral leakage, which occurs because a non-integer number of beats is recorded (Harris, 1978). Zero-padding samples the spectrum on a finer grid but adds no new information. The true frequency resolution is still 1/T, which is 0.033 Hz (2.0 bpm) for the 30 s sensor file and 0.016 Hz (1.0 bpm) for the 62 s video.

**Peak picking.** The HR is taken as the frequency of the largest spectral peak within the 0.67–3.0 Hz band, multiplied by 60. Limiting the search to this band lowers the risk of selecting the second harmonic, which is visible in both spectra, but cannot rule it out: a pulse whose second harmonic were stronger than its fundamental would still be read at twice the true rate. The code therefore prints a warning when there is a strong peak at half the chosen frequency. A parabola fitted through the peak bin and its two neighbours gives a sub-bin estimate of the peak position.

**Time-domain check.** To cross-check the FFT estimate, we detect individual beats in the filtered signal using `scipy.signal.find_peaks`. Because the intensity drops sharply at each beat, the signal is inverted first so that troughs are detected. Two constraints suppress false detections: a minimum distance of 1/3 s (one beat at 180 bpm) and a minimum prominence of half the signal's standard deviation, which excludes the small ripples caused by the dicrotic notch. Beats in the first and last second are discarded because they are distorted by the filter's start-up transient. Each beat time is refined using parabolic interpolation; without this step, every inter-beat interval (IBI) would be an integer multiple of the 33 ms sample spacing, restricting beat-to-beat HR to steps of about 3 bpm. HR is reported as 60 divided by the median IBI, alongside the standard deviation of the IBIs (IBI SD) as a simple measure of variability. This is similar to the SDNN used in heart-rate variability analysis (Task Force, 1996), but we did not check that every beat was a normal sinus beat. IBIs more than 30% away from the median are flagged as possible missed or extra beats; none were flagged in either recording.

**Sliding window.** We also compute the FFT HR in 10 s windows moved in 1 s steps, to see how HR changes during the recording.

**Validation.** Before using the real data we tested the pipeline on a synthetic 72 bpm pulse wave with a second harmonic, linear drift and Gaussian noise added. The FFT gave 71.98 bpm and peak detection gave 71.6 bpm, so both methods recover a known rate.

### 2.3 Problem 1: optical sensor

The CSV file has no header and two columns, time (s) and intensity. We loaded it with `pandas.read_csv`. It has 913 samples over 30.4 s with no missing values. The raw signal was plotted against time (Task 1.1) and then passed through the pipeline described above (Task 1.2).

### 2.4 Problem 2: video

The video (1080 × 1920 pixels, 1852 frames, nominal 29.98 fps) was read frame by frame with `cv2.VideoCapture`. Each frame was converted to greyscale with `cv2.cvtColor` (ITU-R BT.601 weights: Y = 0.299R + 0.587G + 0.114B), and the mean intensity across all pixels was stored. We used the whole frame rather than a small region because the finger covers the entire lens (Figure 3), and averaging about two million pixels removes most of the random noise in individual pixels. Each frame's timestamp was read from the video container (`CAP_PROP_POS_MSEC`) rather than calculated as the frame number divided by fps, since the frame rate was not constant. We also stored the mean red, green and blue values so the colour channels could be compared. To check the whole-frame choice, we also split each greyscale frame into an 8 × 8 grid of 135 × 240-pixel tiles and analysed every tile on its own (`cv2.resize` with `INTER_AREA` returns all the tile means in one call). The mean greyscale signal was plotted against time (Task 2.1) and processed with the same functions as in Problem 1 (Task 2.2).

## 3. Results

### 3.1 Problem 1: optical sensor

[[FIG:fig1_sensor_raw|Figure 1. Raw optical sensor signal (reflected light intensity, arbitrary units) over the 30.4 s recording (Task 1.1).]]

Figure 1 shows a clear periodic waveform with 28 beats. Each cycle is a sharp drop followed by a slower rise. This is the expected shape of a reflectance PPG: when blood arrives in systole, more light is absorbed and the intensity falls. During the first 4 s the baseline drifts more noticeably; one possible cause is the finger still settling onto the sensor.

[[FIG:fig3_sensor_spectrum|Figure 2. FFT magnitude spectrum of the filtered sensor signal. The shaded region is the 40–180 bpm search band; the dashed line marks the dominant peak at 0.927 Hz (55.6 bpm). Smaller peaks near 1.9 and 2.8 Hz are harmonics.]]

The spectrum (Figure 2) has one clear peak at 0.927 Hz, which gives an **HR of 55.6 bpm**. The smaller peaks at about two and three times that frequency are harmonics caused by the non-sinusoidal pulse shape. Peak detection found 26 beats, and the median IBI gives **55.1 bpm** (mean 55.5 bpm). The two methods agree within 0.5 bpm, which is well inside the 2 bpm FFT resolution. The sliding-window HR ranged from 52.9 to 58.0 bpm, and the IBI SD was 57 ms, which is typical beat-to-beat variability at rest. Part of it may be linked to breathing, but breathing was not recorded. To see how much noise the method tolerates, we added white noise to the raw signal (50 seeded runs per level; notebook Section A.5). With noise up to twice the size of the band-passed pulse (in standard deviation), every estimate stayed within 1 bpm of the clean value. At four times the pulse size, one run in 50 locked onto a wrong peak. White noise is a best case, because most of it lies outside the 0.67–3 Hz band and is filtered out.

### 3.2 Problem 2: video

[[FIG:fig6_video_frame|Figure 3. A frame from the middle of the video in colour (left) and greyscale (right). The finger fills the whole field of view and is lit from behind by the flash.]]

[[FIG:fig7_video_gray_raw|Figure 4. Mean greyscale value of each video frame over time (Task 2.1).]]

Figure 4 shows a pulsatile signal of about 4–6 grey levels on top of a slow downward drift: the mean of the last 5 s is 9.8 grey levels below the mean of the first 5 s. We did not measure the cause of this drift. Possible causes include gradual changes in finger pressure, the camera's automatic exposure and warming of the LED. The band-pass filter removes it.

[[FIG:fig9_video_spectrum|Figure 5. FFT magnitude spectrum of the filtered mean greyscale signal. The dominant peak is at 1.192 Hz (71.5 bpm); the second harmonic is visible at 2.4 Hz.]]

The video spectrum (Figure 5) is cleaner than the sensor spectrum. It has one sharp peak at 1.192 Hz, an **HR of 71.5 bpm**. Peak detection found 72 beats and gave **72.3 bpm** from the median IBI (71.9 bpm from the mean IBI). The sliding-window HR stayed between 69.6 and 74.7 bpm (Figure 6), with an IBI SD of 28 ms.

[[FIG:fig10_video_hr_time|Figure 6. Heart rate over time from the video: beat-to-beat HR (60/IBI, orange), FFT HR in a 10 s sliding window (blue) and the FFT HR of the whole recording (dashed).]]

Table 2 compares the colour channels. All channels give the same HR to within 0.1 bpm. Their spectral SNR, computed on the unfiltered spectrum so that noise outside the filter band is included, is between 9.4 and 10.7 dB. Red has the largest absolute pulse amplitude, because haemoglobin absorbs green and blue light strongly and most of the light that gets through the finger is red. The green and blue channels are dark (mean below 20 out of 255) but show the largest relative modulation. Verkruysse et al. (2008) also found the strongest pulsatile signal in the green channel, although they used remote, ambient-light PPG rather than a finger on the lens. Dark channels are more susceptible to 8-bit quantisation, and green had the lowest SNR (9.4 dB). The greyscale signal is mostly red, so it inherits the strong red pulse and is a reasonable choice for this kind of recording.

[[TABLE2]]

Table 3 shows how the estimated HR depends on recording length. With only 5–20 s of video the estimate is 1.7–3.2 bpm above the full-length value. The frequency resolution (1/T) is coarse for short clips, and the true HR also changes over time. From 30 s onwards the estimate stays within 1 bpm of the 60 s result.

[[TABLE3]]

Figure 7 shows the tile analysis. All 64 tiles have their dominant spectral peak at 71.5–71.6 bpm, the same as the whole frame, so the result is not driven by one bright or noisy patch. This agreement does not prove that every tile carries a true pulse, since an artefact shared by the whole frame would agree too. The centre of the frame, nearest the flash, is brightest (about 70 grey levels against 50 at the corners). The relative modulation (AC/DC) is the other way round, about 8 % in the centre and up to 14 % in the darker bottom rows, partly because the DC level is smaller there. SNR varies only from 10.2 to 10.9 dB. Keeping the best single tile or the 16 best tiles raises the SNR by about 0.2 dB over the whole frame, and because those tiles were chosen on the same data, even that gain is optimistic. For this video the whole-frame mean therefore loses almost nothing.

[[FIG:fig11_video_roi_maps|Figure 7. The video split into an 8 × 8 grid of tiles. From left: mean grey level, relative pulse amplitude (AC/DC), pulse SNR and FFT heart rate of each tile.]]

## 4. Discussion

**What the results mean.** Both recordings give plausible resting heart rates. The sensor value (about 56 bpm) is at the low end of the normal resting range of roughly 50–90 bpm (Spodick et al., 1992), which is common in fit young adults. The video value (about 72 bpm) is in the middle of that range. The two recordings were made separately, so they are not expected to match. In each recording the frequency-domain and time-domain methods agree within 1 bpm, so we are fairly confident that the pipeline picks up the pulse in each signal and not an artefact. We cannot say how accurate the values are in absolute terms, because no ECG or pulse oximeter was recorded at the same time.

**Sources of error.**

- *Frequency resolution.* The FFT gives one average HR for the whole window, with a resolution of 1/T. Interpolation helps locate the peak, but a 30 s recording still cannot separate rates less than about 2 bpm apart, and shorter windows are less reliable (Table 3).
- *Non-stationary HR.* Heart rate is never constant. The FFT spreads the variation into a wider peak, and one number hides the swings of about 5 bpm in Figure 6, so the FFT value is best read as the dominant rate over the recording.
- *Harmonics and noise peaks.* In a weak signal the second harmonic or a motion peak can be larger than the fundamental. The band limit, the harmonic warning and the time-domain check make this less likely but cannot rule it out.
- *Motion and contact pressure.* Moving the finger or pressing harder changes the blood volume and the light path. This causes baseline drift (Figure 4) and can put artefacts inside the cardiac band, where no fixed filter can remove them (Allen, 2007).
- *Camera processing.* Phone cameras adjust exposure, gain and white balance on their own and compress the video. Each of these changes frame brightness for reasons unrelated to blood volume. The variable frame rate adds timing jitter; we dealt with it by using the stored timestamps.
- *Quantisation and saturation.* An 8-bit channel can only change in integer grey levels, and the pulse in the green and blue channels spanned about 2 levels peak-to-peak. At the other end, a channel near 255 can clip. Here red peaked near 190, so it did not saturate.
- *Subject factors.* Skin tone, finger temperature (cold hands are poorly perfused) and arrhythmia all affect PPG quality (Bent et al., 2020). With an irregular rhythm such as atrial fibrillation, a single spectral peak means little.

**Possible improvements.**

- Compare the pipeline with a simultaneous reference (ECG or a clinical pulse oximeter) on many subjects, and report the mean error and Bland–Altman limits of agreement.
- Lock exposure, focus and white balance during acquisition, and capture the video at a fixed frame rate.
- Use the red channel, or pick the channel with the best SNR automatically, and add a signal-quality index that throws out windows with motion.
- Use Welch's method or a short-time Fourier transform for a smoother HR over time, and follow the peak from one window to the next so the estimate does not jump to a harmonic.
- Use adaptive peak detection (Elgendi, 2012) so the method copes with irregular rhythms, and use the beat-to-beat intervals for HRV analysis.
- Process frames in real time on the phone using a downsampled image or a fixed region of interest to cut the computing cost. Figure 7 suggests little accuracy is lost when the finger covers the lens; a partly covered lens or a moving finger would need automatic ROI selection, which we did not test.

## 5. Conclusion

We wrote one Python pipeline that estimates heart rate from a PPG signal. It resamples the signal onto a uniform grid, applies a zero-phase band-pass filter, finds the peak of a windowed, zero-padded FFT, and checks the result by detecting individual beats. It gives 55.6 bpm for the optical sensor and 71.5 bpm for the fingertip video, and in both cases the beat detector agrees within 1 bpm. For the phone video the two methods agreed about as closely as for the dedicated sensor, and every part of the frame gave the same rate. This suggests that a camera with its flash can measure resting HR if the recording is about 30 s or longer and the finger is kept still. We could not test accuracy against a reference device, and that would be the next step.

## 6. Team contributions and version control

Chengze Du (@dcz66614) was Person A: they set up the project folder, notebook, report document and data folder, initialised the Git repository in VS Code, published it to GitHub and invited the other members. They also added the spatial region-of-interest analysis of the video (8 × 8 grid, Figure 7) and did the final check of the report before submission. Zhengyao Luo (@Zhengyao779) rewrote the README with the member list, method summary, run instructions and results. Quanchen Shi (@Shi333ly) added the group details and this contributions section to the report and exported the PDF. Zhengkang Shi (@dawson0412) added the noise-robustness test for Problem 1 (notebook Section A.5, `sensor_noise_robustness.csv`). Harry Zhang (@And0RR) was assigned the submission packaging task, which covers `make_submission.py` for building the Moodle ZIP and the dist/ entry in .gitignore. All members cloned the repository, worked on the `main` branch, pulled before starting work and pushed after every commit.

## 7. Declaration of AI use

This coursework falls under UCL Category 2 (AI used in an assistive way). The following AI tools were used:

- **Anthropic Claude Opus 5.5** (model `claude-opus-5-5`, through the Claude Code desktop app): helped write the analysis code in the Jupyter notebook (including the region-of-interest analysis and the noise-robustness test), the README text, `make_submission.py` and the first draft of this report, and checked the reference details against PubMed. A separate Claude Opus 5.5 sub-agent opened every DOI link and compared it with Crossref metadata to confirm that each reference exists and is cited correctly.
- **OpenAI Codex CLI 0.169.0 with GPT-6.2-sol**: reviewed the notebook code and suggested fixes (checks on timestamps and filter limits, a harmonic warning, filtering each segment separately in the duration test, computing the SNR on the unfiltered spectrum, and more careful wording of some claims). We checked each suggestion before applying it, and the main results did not change.
- **OpenAI Codex (GPT-6)**, used by Zhengkang Shi: helped integrate the noise-robustness test into the notebook (Section A.5), correct how the number of runs is reported, fill in the project details and check that the notebook runs.
- **Google Antigravity CLI 1.5.17 with Gemini 4 Neon**: proofread and polished the English throughout the report.
- **"humanizer" skill for Claude Code**: used to edit the report wording so that it reads more plainly and naturally.

The group read, ran and checked all AI output. The final code, results, interpretation and decisions are our own, and we take full responsibility for the submitted work.

## References

Allen, J. (2007) 'Photoplethysmography and its application in clinical physiological measurement', *Physiological Measurement*, 28(3), pp. R1–R39. doi:10.1088/0967-3334/28/3/R01.

Bent, B., Goldstein, B.A., Kibbe, W.A. and Dunn, J.P. (2020) 'Investigating sources of inaccuracy in wearable optical heart rate sensors', *npj Digital Medicine*, 3, 18. doi:10.1038/s41746-020-0226-6.

Bradski, G. (2000) 'The OpenCV Library', *Dr. Dobb's Journal of Software Tools*, 25(11), pp. 120–125. Available at: https://www.drdobbs.com/open-source/the-opencv-library/184404319 (archived copy: http://web.archive.org/web/20201004004817/https://www.drdobbs.com/open-source/the-opencv-library/184404319, accessed 26 November 2026).

Coppetti, T. et al. (2017) 'Accuracy of smartphone apps for heart rate measurement', *European Journal of Preventive Cardiology*, 24(12), pp. 1287–1293. doi:10.1177/2047487317702044.

de Haan, G. and Jeanne, V. (2013) 'Robust pulse rate from chrominance-based rPPG', *IEEE Transactions on Biomedical Engineering*, 60(10), pp. 2878–2886. doi:10.1109/TBME.2013.2266196.

Elgendi, M. (2012) 'On the analysis of fingertip photoplethysmogram signals', *Current Cardiology Reviews*, 8(1), pp. 14–25. doi:10.2174/157340312801215782.

Harris, C.R. et al. (2020) 'Array programming with NumPy', *Nature*, 585, pp. 357–362. doi:10.1038/s41586-020-2649-2.

Harris, F.J. (1978) 'On the use of windows for harmonic analysis with the discrete Fourier transform', *Proceedings of the IEEE*, 66(1), pp. 51–83. doi:10.1109/PROC.1978.10837.

Hertzman, A.B. (1937) 'Photoelectric plethysmography of the fingers and toes in man', *Proceedings of the Society for Experimental Biology and Medicine*, 37(3), pp. 529–534. doi:10.3181/00379727-37-9630.

Jonathan, E. and Leahy, M. (2010) 'Investigating a smartphone imaging unit for photoplethysmography', *Physiological Measurement*, 31(11), pp. N79–N83. doi:10.1088/0967-3334/31/11/N01.

Scully, C.G. et al. (2012) 'Physiological parameter monitoring from optical recordings with a mobile phone', *IEEE Transactions on Biomedical Engineering*, 59(2), pp. 303–306. doi:10.1109/TBME.2011.2163157.

Spodick, D.H. et al. (1992) 'Operational definition of normal sinus heart rate', *American Journal of Cardiology*, 69(14), pp. 1245–1246. doi:10.1016/0002-9149(92)90947-W.

Tamura, T., Maeda, Y., Sekine, M. and Yoshida, M. (2014) 'Wearable photoplethysmographic sensors—past and present', *Electronics*, 3(2), pp. 282–302. doi:10.3390/electronics3020282.

Task Force of the European Society of Cardiology and the North American Society of Pacing and Electrophysiology (1996) 'Heart rate variability: standards of measurement, physiological interpretation and clinical use', *Circulation*, 93(5), pp. 1043–1065. doi:10.1161/01.CIR.93.5.1043.

Verkruysse, W., Svaasand, L.O. and Nelson, J.S. (2008) 'Remote plethysmographic imaging using ambient light', *Optics Express*, 16(26), pp. 21434–21445. doi:10.1364/OE.16.021434.

Virtanen, P. et al. (2020) 'SciPy 1.0: fundamental algorithms for scientific computing in Python', *Nature Methods*, 17, pp. 261–272. doi:10.1038/s41592-019-0686-2.
