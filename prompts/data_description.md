## Data description
Rows: 8500, columns: 23

| Column | dtype | Description |
|---|---|---|
| user_id | int64 | Unique participant identifier |
| age | int64 | Age (16-65) |
| gender | str | Male / Female / Non-Binary |
| chronotype | str | Early Bird / Night Owl / Intermediate |
| occupation | str | Student / Professional / Freelancer / Retired / Unemployed |
| bedtime_hour | float64 | Bedtime in 24h format (e.g. 23.5 = 11:30 PM, 1.25 = 1:15 AM) |
| screen_time_before_bed_min | int64 | Minutes of screen usage before sleep |
| primary_app_category | str | Dominant app type used before bed |
| screen_brightness_pct | int64 | Screen brightness level (%) |
| blue_light_filter_on | bool | Whether blue-light filter / night mode was active |
| caffeine_intake_mg | int64 | Total daily caffeine intake in mg |
| caffeine_last_hour | float64 | Hour of last caffeine intake (24h format) |
| physical_activity_min | int64 | Daily exercise minutes |
| room_temperature_f | float64 | Bedroom temperature (F) |
| ambient_noise_db | float64 | Bedroom ambient noise level (dB) |
| sleep_onset_latency_min | float64 | Time to fall asleep (minutes) |
| total_sleep_hours | float64 | Total hours of sleep obtained |
| rem_sleep_pct | float64 | % of total sleep that was REM |
| deep_sleep_pct | float64 | % of total sleep that was deep / slow-wave |
| awakenings_count | int64 | Number of mid-sleep awakenings |
| sleep_efficiency_pct | float64 | Time asleep / time in bed x 100 |
| next_day_fatigue_score | float64 | Next-day fatigue score (1-10) |
| sleep_debt_category | str | Sleep debt category: No Debt / Mild / Moderate / Severe |

First 5 rows (CSV):
```
user_id,age,gender,chronotype,occupation,bedtime_hour,screen_time_before_bed_min,primary_app_category,screen_brightness_pct,blue_light_filter_on,caffeine_intake_mg,caffeine_last_hour,physical_activity_min,room_temperature_f,ambient_noise_db,sleep_onset_latency_min,total_sleep_hours,rem_sleep_pct,deep_sleep_pct,awakenings_count,sleep_efficiency_pct,next_day_fatigue_score,sleep_debt_category
1,32,Female,Intermediate,Student,23.94,102,Social Media,100,False,264,21.5,73,73.5,32.6,60.3,5.67,15.2,13.5,11,63.7,8.85,Moderate
2,26,Female,Intermediate,Student,0.06,14,Short-Form Video,87,True,18,12.6,25,66.8,44.3,24.5,7.42,16.9,22.3,1,92.9,2.98,No Debt
3,34,Male,Night Owl,Professional,1.48,58,Messaging,76,True,62,16.5,48,68.0,45.6,21.9,6.98,20.2,18.5,2,84.6,3.9,Mild
4,43,Female,Intermediate,Professional,22.42,48,Social Media,56,False,42,18.9,9,72.3,42.3,34.5,7.67,14.4,17.3,6,79.9,4.81,No Debt
5,25,Male,Early Bird,Professional,22.43,29,Streaming,96,True,78,16.3,5,80.1,10.0,37.4,6.31,16.6,16.1,0,89.3,3.88,Mild
```

df.describe(include='all'):
```
                             count unique               top  freq       mean          std   min      25%     50%      75%     max
user_id                     8500.0    NaN               NaN   NaN     4250.5  2453.882977   1.0  2125.75  4250.5  6375.25  8500.0
age                         8500.0    NaN               NaN   NaN  28.099647     9.007551  16.0     21.0    27.0     34.0    65.0
gender                        8500      3            Female  4106        NaN          NaN   NaN      NaN     NaN      NaN     NaN
chronotype                    8500      3      Intermediate  3466        NaN          NaN   NaN      NaN     NaN      NaN     NaN
occupation                    8500      5      Professional  2980        NaN          NaN   NaN      NaN     NaN      NaN     NaN
bedtime_hour                8500.0    NaN               NaN   NaN  13.883186    10.836579   0.0     1.09    22.2    23.15    24.0
screen_time_before_bed_min  8500.0    NaN               NaN   NaN  53.744118    35.349292   5.0     29.0    45.0     68.0   240.0
primary_app_category          8500      7  Short-Form Video  2468        NaN          NaN   NaN      NaN     NaN      NaN     NaN
screen_brightness_pct       8500.0    NaN               NaN   NaN  68.770235     18.92309   5.0     56.0    69.0     83.0   100.0
blue_light_filter_on          8500      2             False  5563        NaN          NaN   NaN      NaN     NaN      NaN     NaN
caffeine_intake_mg          8500.0    NaN               NaN   NaN      79.65    78.348824   0.0     22.0    55.5    113.0   500.0
caffeine_last_hour          8500.0    NaN               NaN   NaN  15.905871     3.844196   6.0     13.2    16.0     18.7    23.0
physical_activity_min       8500.0    NaN               NaN   NaN  29.761882    30.000228   0.0      8.0    20.0     42.0   180.0
room_temperature_f          8500.0    NaN               NaN   NaN  70.083506     3.962443  58.0     67.4    70.1     72.7    82.0
ambient_noise_db            8500.0    NaN               NaN   NaN  34.972753    10.011726  10.0     28.2    35.0     41.5    70.0
sleep_onset_latency_min     8500.0    NaN               NaN   NaN  31.396459     8.710716   6.0     25.5    30.8     36.7    75.2
total_sleep_hours           8500.0    NaN               NaN   NaN   6.779473     0.865113  3.91     6.18    6.77     7.37    9.69
rem_sleep_pct               8500.0    NaN               NaN   NaN  16.925612     2.426697   7.6     15.3    16.9     18.6    27.3
deep_sleep_pct              8500.0    NaN               NaN   NaN  17.541812     2.377407   9.1     15.9    17.5     19.1    28.7
awakenings_count            8500.0    NaN               NaN   NaN   2.328941     1.619038   0.0      1.0     2.0      3.0    11.0
sleep_efficiency_pct        8500.0    NaN               NaN   NaN  81.989035     4.577948  59.6     79.1    82.2     85.1    95.4
next_day_fatigue_score      8500.0    NaN               NaN   NaN   4.549893     0.954115  1.07     3.89    4.52     5.18    8.85
sleep_debt_category           8500      4              Mild  4393        NaN          NaN   NaN      NaN     NaN      NaN     NaN
```