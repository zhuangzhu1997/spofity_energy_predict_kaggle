---
layout: default
title: Predicting Spotify Track Energy Across Five Genres
---

## Introduction

Can we predict Spotify's Energy score from a track's audio features and catalog metadata? I explore 89,740 unique tracks across 114 genre labels and build a prediction model for five selected genres.

Spotify's Energy score ranges from 0 to 1 and measures the perceived intensity and activity of a track. An estimate could help a catalog group tracks by intensity when the score is missing.

The original track table, `music_tracks.csv`, contains 114,000 rows with 1,000 records for each genre. A track can appear under multiple genre labels. The accompanying `artists.csv` contains artist names, follower counts, popularity scores, and genre tags. The analysis uses the DSC 80 Spotify dataset, which is adapted from an upstream Kaggle dataset. [Course dataset description](https://dsc80.com/proj04/project4-music/) · [Upstream dataset](https://www.kaggle.com/datasets/yamaerenay/spotify-dataset-19212020-600k-tracks/data)

The key track columns are `track_id`, Spotify's identifier for each track, and `track_genre`, the label attached to each record. `energy` is the target. `loudness` measures overall level in decibels, `danceability` describes suitability for dancing, `acousticness` measures how likely a track is to be acoustic, `tempo` is estimated beats per minute, and `time_signature` is the estimated number of beats per measure. The `artists` column records artist credits, and `popularity` is a Spotify score from 0 to 100.

Four other audio inputs describe what a recording sounds like. `speechiness` reflects spoken content, `instrumentalness` estimates whether vocals are absent, `liveness` estimates the presence of a live audience, and `valence` measures how positive the music sounds. [Spotify dataset field definitions](https://dsc80.com/proj04/project4-music/#dataset-description)

## Data Cleaning and Exploratory Data Analysis

### Data cleaning

#### Tracks

- I removed the CSV index column `Unnamed: 0` and dropped one record with no track, album, or artist name. That record also had zero duration. I trimmed surrounding whitespace from the name columns.
- I treated zeros in `tempo` and values of 0 or 1 in `time_signature` as missing. When a track appeared under multiple labels and a copy had a valid tempo, I used that value. All valid tempo values agreed within each track ID.
- I dropped `release_date` because records for the same track ID could have conflicting dates. I matched 23,342 of the original 114,000 rows (20.5%) to the upstream table by track ID. Among IDs with multiple records, dates conflicted for 1.5% of matched IDs and 79.0% of unmatched IDs. For example, the course file assigns tracks from *The Complete Hank Williams* to years from 1956 through 2023, while Spotify lists the album as released in 1998.
- I kept one row per `track_id` so each track ID appears only once in the track-level analyses and belongs to a single model split. I used the median of the distinct popularity scores as the track's reference popularity and recorded the minimum, maximum, and whether they differed. I converted the columns to pandas dtypes that preserve missing values.

`tracks_cleaned` contains 89,740 rows, one per track ID. The first five rows are shown with selected columns.

| Track | Artist credits | Energy | Loudness (dB) | Danceability | Tempo (BPM) |
| --- | --- | ---: | ---: | ---: | ---: |
| Comedy | Gen Hoshino | 0.461 | $$-6.746$$ | 0.676 | 87.917 |
| Ghost - Acoustic | Ben Woodward | 0.166 | $$-17.235$$ | 0.420 | 77.489 |
| To Begin Again | Ingrid Michaelson and ZAYN | 0.359 | $$-9.734$$ | 0.438 | 76.332 |
| Can't Help Falling In Love | Kina Grannis | 0.0596 | $$-18.515$$ | 0.266 | 181.740 |
| Hold On | Chord Overstreet | 0.443 | $$-9.681$$ | 0.618 | Missing |

#### Track–genre pairs

- After removing the track record with missing names, I selected `track_id` and `track_genre` before collapsing the track table to one row per ID.
- I removed 450 repeated pairs. A track with several genre labels keeps one row for each label. I use `track_id` to link these labels to the audio features for genre comparisons.

`genre_track_cleaned` contains 113,549 unique track–genre pairs across 114 genre labels. The first five rows are shown below.

| Track ID | Track genre |
| --- | --- |
| `5SuOikwiRyPMVoIQDJUgSV` | acoustic |
| `4qPNDBW1i3p13qLCt0Ki3A` | acoustic |
| `1iJBSr7s7jYXzM8EGcbK5b` | acoustic |
| `6lfxq3CG4xtTiEg7opyCyx` | acoustic |
| `5vjLSffimiIP26QG5WcN2K` | acoustic |

#### Artists

- I read blank fields as missing and preserved the literal artist name `"None"`. I used the unique artist `id` as the key and kept rows with shared names because different artists can share a name.
- I replaced the original `genres` text with a parsed list (`genres_list`) and added a count (`n_genres`). I counted empty lists as zero recorded tags.
- I kept the 11 artists with blank follower counts and left those values missing when converting the column types. I analyzed this table separately. The prediction model takes its artist credits directly from the track table.

`artists_cleaned` contains 1,162,095 rows, one per artist ID. The first five rows are shown below.

| Artist ID | Artist name | Followers | Popularity | Genre tags | Number of tags |
| --- | --- | ---: | ---: | --- | ---: |
| `0DheY5irMjBUeLybbCUEZ2` | Armid & Amir Zare Pashai feat. Sara Rouzbehani | 0 | 0 | `[]` | 0 |
| `0DlhY15l3wsrnlfGio2bjU` | ปูนา ภาวิณี | 5 | 0 | `[]` | 0 |
| `0DmRESX2JknGPQyO15yxg7` | Sadaa | 0 | 0 | `[]` | 0 |
| `0DmhnbHjm1qw6NCYPeZNgJ` | Tra'gruda | 0 | 0 | `[]` | 0 |
| `0Dn11fWM7vHQ3rinvWEl4E` | Ioannis Panoutsopoulos | 2 | 0 | `[]` | 0 |

#### Cleaned column dictionary

| Column | Cleaned table | Meaning |
| --- | --- | --- |
| `track_id` | `tracks_cleaned`, `genre_track_cleaned` | Spotify track ID. It is unique in the tracks table and forms a unique pair with `track_genre` in the genre table. |
| `artists` | `tracks_cleaned` | Credited artist names. Multiple names are separated by a semicolon. |
| `album_name` | `tracks_cleaned` | Name of the album associated with the track. |
| `track_name` | `tracks_cleaned` | Track title. |
| `duration_ms` | `tracks_cleaned` | Track length in milliseconds. |
| `explicit` | `tracks_cleaned` | Whether Spotify flags the track as containing explicit content. |
| `danceability` | `tracks_cleaned` | Suitability for dancing based on rhythm and beat characteristics, scored from 0 to 1. |
| `energy` | `tracks_cleaned` | Perceived intensity and activity, scored from 0 to 1. This is the prediction target. |
| `key` | `tracks_cleaned` | Estimated musical key, coded from 0 (C) to 11 (B). |
| `loudness` | `tracks_cleaned` | Overall track loudness in decibels. |
| `mode` | `tracks_cleaned` | Major (`1`) or minor (`0`) mode. |
| `speechiness` | `tracks_cleaned` | Extent to which the track contains spoken words, scored from 0 to 1. |
| `acousticness` | `tracks_cleaned` | Confidence that the recording is acoustic, scored from 0 to 1. |
| `instrumentalness` | `tracks_cleaned` | Likelihood that the track has no vocals, scored from 0 to 1. |
| `liveness` | `tracks_cleaned` | Likelihood that a live audience was present, scored from 0 to 1. |
| `valence` | `tracks_cleaned` | How positive the track sounds, scored from 0 to 1. |
| `time_signature` | `tracks_cleaned` | Estimated beats per measure. The cleaned values are 3, 4, 5, or missing. |
| `tempo` | `tracks_cleaned` | Estimated beats per minute. A track can have a missing estimate. |
| `popularity_ref` | `tracks_cleaned` | Median of the distinct popularity scores observed for the track. |
| `popularity_min` | `tracks_cleaned` | Lowest observed popularity score for the track. |
| `popularity_max` | `tracks_cleaned` | Highest observed popularity score for the track. |
| `popularity_conflict` | `tracks_cleaned` | Whether the track has more than one distinct observed popularity score. |
| `track_genre` | `genre_track_cleaned` | Genre label assigned to the track in the source file. |
| `id` | `artists_cleaned` | Unique Spotify artist ID. |
| `followers` | `artists_cleaned` | Artist's Spotify follower count, which may be missing. |
| `name` | `artists_cleaned` | Artist name. Several artist IDs may share a name. |
| `popularity` | `artists_cleaned` | Spotify popularity score for the artist, from 0 to 100. |
| `genres_list` | `artists_cleaned` | Parsed list of recorded genre tags for the artist. |
| `n_genres` | `artists_cleaned` | Number of tags in `genres_list`. An empty list has a count of zero. |

[Source field definitions from DSC 80](https://dsc80.com/proj04/project4-music/#dataset-description)

### Univariate analysis

Energy is left-skewed, with more tracks concentrated toward the high end of the scale. The median Energy score among the cleaned tracks is 0.676.

<iframe src="assets/energy-distribution.html" title="Distribution of Spotify Energy scores" style="display: block; width: 100%; border: 0;" height="410" loading="lazy"></iframe>

### Bivariate analysis

#### Energy and loudness

Energy and loudness are strongly positively correlated across all 89,740 cleaned tracks (Pearson $$r = 0.759$$). Louder tracks generally have higher Energy scores, consistent with both measures being derived from the audio. The scatterplot shows a sample of 20,000 tracks.

<iframe src="assets/energy-vs-loudness.html" title="Spotify Energy and loudness scatterplot" style="display: block; width: 100%; border: 0;" height="440" loading="lazy"></iframe>

#### Energy by genre

I kept sleep and classical because they had similarly low median Energy but different distribution shapes in the exploratory analysis. Using only Energy scores from the training set, I added three genres by maximizing the smallest Wasserstein distance among the ten pairs of genres. When groups tied, I chose the one with the highest average distance. This selected tango, reggaeton, and death metal, alongside sleep and classical.

I kept the original Spotify labels. The five groups span music tagged for sleep, classical repertoire, two distinct dance traditions in tango and reggaeton, and extreme metal. Sleep and classical have low medians, with sleep spread across a wider range. Tango falls in the middle, reggaeton tends higher, and most death metal tracks are near the top of the scale.

<iframe src="assets/energy-by-genre.html" title="Training set Energy distributions for sleep, classical, tango, reggaeton, and death metal" style="display: block; width: 100%; border: 0;" height="450" loading="lazy"></iframe>

The relationship between genre and audio features also varies across the full set of 114 labels. Among the seven audio features examined, speechiness has the strongest absolute association with the comedy label ($$r = 0.625$$), consistent with substantial spoken content. Opera tracks have lower average danceability than the remaining tracks (0.313 versus 0.565).

#### Genre by features

For each genre, I encode whether each unique track carries that genre tag, then compute the Pearson correlation between that binary indicator and each of seven audio features. I select the feature with the largest absolute correlation for each genre. The table shows the five largest and five smallest signed correlations among the selected features.

|                | feature          |          $$r$$ | n_tracks |
|:---------------|:-----------------|---------------:|---------:|
| comedy         | speechiness      |  $$0.624981$$  |      996 |
| study          | instrumentalness |  $$0.201743$$  |      998 |
| minimal-techno | instrumentalness |  $$0.187183$$  |      998 |
| classical      | acousticness     |  $$0.178221$$  |      933 |
| new-age        | instrumentalness |  $$0.176864$$  |      994 |
| opera          | danceability     | $$-0.148961$$  |      992 |
| iranian        | danceability     | $$-0.156342$$  |      988 |
| black-metal    | danceability     | $$-0.159267$$  |      997 |
| grindcore      | danceability     | $$-0.174108$$  |      998 |
| sleep          | danceability     | $$-0.236859$$  |     1000 |

The next table shows the ten genres whose strongest individual feature has the smallest absolute correlation with genre membership. These labels have weak associations with the individual features examined here.

|            | feature          |          $$r$$ | n_tracks | $$\vert r \vert$$ |
|:-----------|:-----------------|---------------:|---------:|------------------:|
| anime      | instrumentalness |  $$0.0294272$$ |      999 |     $$0.0294272$$ |
| psych-rock | valence          |  $$0.0379651$$ |      996 |     $$0.0379651$$ |
| indie      | instrumentalness | $$-0.0394236$$ |      997 |     $$0.0394236$$ |
| german     | energy           | $$-0.0395589$$ |      963 |     $$0.0395589$$ |
| indie-pop  | instrumentalness | $$-0.0430991$$ |     1000 |     $$0.0430991$$ |
| turkish    | instrumentalness | $$-0.0451395$$ |      999 |     $$0.0451395$$ |
| folk       | acousticness     |  $$0.0462291$$ |      999 |     $$0.0462291$$ |
| emo        | instrumentalness | $$-0.0469184$$ |     1000 |     $$0.0469184$$ |
| indian     | acousticness     |  $$0.0491991$$ |      999 |     $$0.0491991$$ |
| swedish    | instrumentalness | $$-0.0495781$$ |     1000 |     $$0.0495781$$ |

### Interesting aggregates

I grouped tracks by their reference popularity score and computed the mean of five audio features in each band.

| Popularity band | Tracks | Danceability | Energy | Valence | Acousticness | Liveness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 9,347 | 0.556 | 0.578 | 0.483 | 0.390 | 0.190 |
| $$(0, 20]$$ | 15,738 | 0.562 | 0.652 | 0.449 | 0.287 | 0.203 |
| $$(20, 40]$$ | 30,033 | 0.545 | 0.654 | 0.492 | 0.336 | 0.244 |
| $$(40, 60]$$ | 25,786 | 0.572 | 0.618 | 0.444 | 0.341 | 0.216 |
| $$(60, 80]$$ | 8,335 | 0.595 | 0.640 | 0.487 | 0.276 | 0.181 |
| $$(80, 100]$$ | 501 | 0.659 | 0.668 | 0.513 | 0.209 | 0.175 |

The heatmap shows the mean in each cell. The color indicates how many standard deviations that mean is above or below the average of the six band means for the same feature.

<iframe src="assets/popularity-audio-features.html" title="Heatmap of mean audio features by popularity band" style="display: block; width: 100%; border: 0;" height="400" loading="lazy"></iframe>

Tracks in the highest popularity band have higher average danceability and lower average acousticness and liveness than tracks in the other bands. Energy and valence show no clear monotonic relationship with popularity.

## Assessment of Missingness

### NMAR analysis

I consider tempo a plausible missing-not-at-random (NMAR) candidate. Beat detection may fail more often for some true tempos, even after accounting for observed audio features. A similar mechanism is plausible for time signature if meter affects extraction. Rhythm-detection confidence or extraction failure codes could help account for those failures. Artist metadata collection logs or an account-availability flag could help explain blank follower counts.

### Missingness dependency

#### Track features

I tested tempo missingness against Energy and whether the track had multiple credited artists. I tested time signature missingness against danceability and the explicit-content flag. In each test, the null hypothesis was that missingness and the compared feature were independent. I permuted the missingness labels 5,000 times and compared the absolute observed difference in group means or proportions with the permutation distribution.

| Missing field | Missing tracks | Compared feature | Mean if missing | Mean if observed | Difference | $$p$$-value |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `tempo` | 15,212 ($$16.95\%$$) | Energy | 0.490 | 0.664 | $$-0.1735$$ | 0.0002 |
| `tempo` | 15,212 ($$16.95\%$$) | Multiple credited artists | $$24.63\%$$ | $$25.28\%$$ | $$-0.65$$ pp | 0.0944 |
| `time_signature` | 1,008 ($$1.12\%$$) | Danceability | 0.351 | 0.565 | $$-0.2139$$ | 0.0002 |
| `time_signature` | 1,008 ($$1.12\%$$) | Explicit-content flag | $$7.24\%$$ | $$8.60\%$$ | $$-1.36$$ pp | 0.1252 |

At the $$0.05$$ significance level, tempo missingness was associated with Energy, and time signature missingness was associated with danceability. Both associations are evidence against missing completely at random (MCAR) for those fields and are consistent with missing at random (MAR) given observed features. The comparisons cannot distinguish MAR from NMAR. I found insufficient evidence of an association with multiple artist credits or the explicit-content flag. Differences between proportions are shown in percentage points (pp).

<iframe src="assets/audio-feature-missingness.html" title="Energy and danceability distributions by missingness status" style="display: block; width: 100%; border: 0;" height="600" loading="lazy"></iframe>

#### Artist follower counts

The artist table has **11 blank follower counts out of 1,162,095 artists (0.0009%)**. I counted the 856,500 empty genre lists separately as zero recorded tags.

I tested whether follower-count missingness was associated with artist popularity. In 20,000 permutations I reassigned the 11 missing labels without replacement, using the absolute difference in group means to assess the observed result. Mean popularity was **7.36** for artists with missing follower counts and **8.80** for artists with observed counts. The difference was **−1.43 points**, with a two-sided **$$p = 0.7359$$**.

The test gives insufficient evidence of an association at the 0.05 level. With only 11 missing records, it has limited ability to detect modest differences. The missingness mechanism remains undetermined. I kept those records for analyses of their observed artist fields.

## Hypothesis Testing

The [genre comparison](#energy-by-genre) shows that sleep and classical tracks have similarly low median Energy scores but visibly different distribution shapes. I compared 1,000 sleep tracks and 933 classical tracks using the two-sample Kolmogorov–Smirnov (KS) statistic in an exploratory permutation test. The groups share no track IDs.

- **Null hypothesis.** The Energy distributions of sleep and classical tracks are the same.
- **Alternative hypothesis.** Their Energy distributions differ.
- **Test statistic.** The maximum absolute difference between the two empirical cumulative distribution functions. This captures differences in shape as well as differences in location.
- **Significance level.** $$\alpha = 0.05$$.

I pooled the Energy scores and randomly reassigned them to groups of the original sizes 1,000 times. The observed KS statistic was **0.2331**. No permutation produced a statistic at least that large, yielding a corrected **$$p = 1/1001 \approx 0.0010$$**. At the $$0.05$$ significance level, I reject the null hypothesis. The sample provides evidence that the two genres have different Energy distributions.

## Framing a Prediction Problem

I frame catalog completion as **regression**. The target is `energy`, a continuous score between 0 and 1. The model estimates Energy for tracks tagged sleep, classical, tango, reggaeton, or death metal.

Spotify computes Energy from audio. I estimate the score from existing audio summaries, including loudness, and from catalog metadata available at prediction time. The genre input uses the five selected tags, and the artist input uses the first credited name recorded in the catalog. Energy values for the artist encoding come from the fitting data.

Loudness and rhythm help describe how intense or active a track sounds. Vocal content, acousticness, and liveness help distinguish recordings with different production or performance styles. Valence, musical key, mode, and duration let the model account for differences in mood, tonality, and track length among recordings with similar loudness.

I use **mean absolute error (MAE)** as the primary metric because it measures the average absolute error directly in Energy units. RMSE gives greater weight to a few large errors. I also report $$R^2$$ to summarize how much variation in Energy the models explain.

## Baseline Model

I keep each track's assignment from the original 80/20 split by track ID, then filter both sides to the five genres. The training set has 3,943 tracks and the testing set has 989. I fit both baselines once on the training set and reuse their test predictions in the final comparison. The same artist can appear in both sets.

- **Training median.** A constant predictor that minimizes absolute error on the training targets.
- **Ridge regression.** A linear model with regularization strength $$\alpha = 10$$. The pipeline constructs features, imputes missing values with medians and adds missingness indicators, standardizes the features, and fits Ridge.

Of the 12 original Ridge inputs, 10 are quantitative, none are ordinal, and two are nominal. The quantitative inputs are danceability, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo, duration, and the estimated beats per measure. I log-transform duration, represent major and minor mode with a binary column, and encode musical key by its sine and cosine so that keys near the ends of the scale remain close. This gives 13 columns before adding missingness indicators. Predictions are clipped to $$[0, 1]$$ for evaluation.

Energy and loudness were strongly associated in the EDA, giving a linear model a useful starting point. Ridge achieved a test MAE of **0.1149**, compared with 0.3065 for the training median. About **43%** of Ridge predictions still had an absolute error greater than 0.10 Energy units.

## Final Model

The final model is a ReLU multilayer perceptron (MLP) regressor. It extends the Ridge inputs with two engineered audio features and uses catalog metadata.

- **Relative amplitude.** $$10^{\mathrm{loudness}/20}$$ converts decibels to linear relative amplitude. I use both representations so the model can use multiplicative changes in amplitude when estimating perceived Energy.
- **Loudness–acousticness interaction.** $$(\mathrm{loudness} + 30) \times \mathrm{acousticness}$$ gives the model a way to represent how the relationship between loudness and Energy may vary with acousticness. The product uses −30 dB as the reference loudness.

### Model pipeline

I fit the feature transformations and the MLP together in a single pipeline. Each validation fit learns its preprocessing from that fold's training rows.

{% include final-model-pipeline.html %}

- **Audio.** I fill missing values with training medians, add separate indicators for missing tempo and time signature, and standardize the audio features.
- **Genre.** When this branch is included, the pipeline learns one binary indicator per selected genre label. A track can activate each selected label that it carries.
- **First credited artist.** An artist's recordings may share production or performance styles. I encode the normalized name of the first credited artist with a smoothed Energy mean. Five-fold cross-fitting encodes each training track with a mapping from the other four folds. Validation and testing tracks use the mapping from all rows used for that fit. An unseen artist receives the mean Energy of those rows.

### Model selection and refit

Genre Energy distributions differ in the EDA, so I compared audio and artist features with and without genre tags. With all three inputs, a single 128-unit layer had a lower mean validation MAE than the two-layer network with 128 and 64 units (0.07971 and 0.08175, respectively). That led me to try wider single layers.

For each feature set, I tried single layers of 64, 128, 512, and 1,024 units and the two-layer network. I trained with Adam using an initial learning rate of 0.001, batches of 512 tracks, and $$L_2$$ regularization with $$\alpha = 0.01$$. Training ran for up to 250 epochs, with a training-loss improvement tolerance of 0.00001 and a patience of 15 epochs.

I fit all ten configurations from scratch on the same three shuffled folds of the training set, for 30 fits in total. I selected the configuration with the lowest mean validation MAE. The five-fold artist encoding happens inside each fit, while the three outer folds measure model performance for selection.

The single 1,024-unit layer with audio, genre, and artist features had the lowest mean validation MAE, **0.07201**, with a standard deviation of **0.00169**. With the same feature set, the 128-unit and 512-unit models had mean validation MAEs of **0.07971** and **0.07301**, respectively.

I refit the selected MLP on all 3,943 tracks in the training set and compared it with the two baselines on the same 989 tracks in the testing set.

| Model | Test MAE | Test $$R^2$$ | Predictions within 0.10 |
| --- | ---: | ---: | ---: |
| Training median | 0.3065 | -0.0002 | 12.64% |
| Ridge regression | 0.1149 | 0.7682 | 57.03% |
| **MLP regression** | **0.0735** | **0.8838** | **75.53%** |

The MLP lowered test MAE by **about 36%** relative to Ridge and had lower MAE in all five genres.

| Genre | Test tracks | Ridge MAE | MLP MAE |
| --- | ---: | ---: | ---: |
| Sleep | 206 | 0.1907 | 0.1348 |
| Classical | 173 | 0.0924 | 0.0627 |
| Tango | 205 | 0.1036 | 0.0718 |
| Reggaeton | 211 | 0.0918 | 0.0538 |
| Death metal | 194 | 0.0918 | 0.0411 |

### Supplementary evaluation at an Energy threshold

I trained Ridge and the MLP as regressors on continuous Energy scores. MAE and $$R^2$$ on those scores are the primary evaluation. After fitting, I asked a separate question about the same predictions. How well can they identify tracks with Energy above 0.5?

I labeled tracks with observed $$\mathrm{Energy} > 0.5$$ as high Energy and the remaining tracks as low Energy. For accuracy and balanced accuracy, I applied the same cutoff to the predicted scores. Accuracy is the proportion of all tracks classified correctly. Balanced accuracy gives the high- and low-Energy groups equal weight by averaging their recalls. ROC AUC uses the original continuous predictions as ranking scores and measures how well they separate the two groups across decision thresholds.

| Prediction source | Accuracy | Balanced accuracy | ROC AUC |
| --- | ---: | ---: | ---: |
| Training-set majority reference | 0.5268 | 0.5000 | 0.5000 |
| Ridge regression scores | 0.8928 | 0.8935 | 0.9606 |
| **MLP regression scores** | **0.9302** | **0.9305** | **0.9764** |

Ranking was harder close to the cutoff. Among the 121 test tracks with observed Energy between 0.40 and 0.60 (excluding 0.60), the MLP's ROC AUC was 0.6971.

## Fairness Analysis

### Does the model perform worse on tracks by unseen artists?

I grouped tracks in the testing set by whether the normalized name of their first credited artist appeared as a first credit in the five-genre training set. The refitted model uses a smoothed artist-specific Energy estimate for seen names and the mean Energy from the training set for unseen names.

- **Null hypothesis.** Artist-level mean squared errors are exchangeable between the seen and unseen groups.
- **Alternative hypothesis.** Artist-weighted RMSE is higher for unseen artists.
- **Test statistic.** Artist-weighted RMSE for unseen artists minus that for seen artists.
- **Significance level.** $$\alpha = 0.05$$.

I first averaged the squared errors within each artist, then averaged across artists in each group and took the square root. This gives each artist equal weight. I ran 10,000 permutations of group membership at the artist level, keeping each artist's tracks together.

| First credited artist | Artists | Test tracks | Artist-weighted RMSE |
| --- | ---: | ---: | ---: |
| Seen during fitting | 349 | 895 | 0.1065 |
| Unseen during fitting | 85 | 94 | 0.1223 |

Artist-weighted RMSE was **0.0158** Energy units higher for unseen artists on this test set. The one-sided permutation test gave **$$p = 0.1436$$**, so the evidence for higher error on unseen artists falls short of the 0.05 significance threshold. Differences in genre mix or track characteristics may also contribute to the observed gap.
