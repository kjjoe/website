---
layout: post
title: "Learned League Data Analysis: Finding the Frauds"
subtitle: Predicting a LLama's rundle from their season stats with a neural network
tags: [trivia, data analysis, machine learning]
---

## I. Introduction

LearnedLeague is an online trivia league where players, known as LLamas, face off against each other every business day to see who can score more points from the 6 given trivia questions. The difference between LearnedLeague and other trivia leagues is that the LLama sets the scoring rubric for their opponent, meaning not only does a LLama have to answer questions, they have to guess what their opponent might also answer correctly and set the scoring rubric against it. More often than not, if a LLama answers more questions correctly than their opponent, they will win. But by playing bad defense (setting a bad scoring rubric), they could still lose. This is truly the beauty of LearnedLeague because if it was just answering 6 random questions every day, it would get boring and not interactive.

With thousands of LLamas playing each season, there is a distribution of skill, knowledge, and sometimes luck. LLamas are divided into different “rundles”, labeled from A to E where Rundle A is the highest echelon for LLamas and Rundle E contains the bottom of the barrel, the smooth-brained LLamas, the complete and utter failures of the entire trivia world. Over 25 match days, LLamas accrue wins, losses, and ties. Based on performance, LLamas can move between rundles. Given this defense mechanic and rundles, a lot of statistics are produced and shown to LLamas beyond just wins, losses, and ties \- they also include data like number of correct answers, defensive efficiency, correct answers against, and more.

The objective of this paper is there is a relationship between a LLama's statistics and their rundle. My plan is to use machine learning to predict a LLama's rundle based on their stats from a season. My expectation is that there are clear differences between the stats of a Rundle A LLama and a Rundle E LLama, but could this ML model notice the difference between a LLama in Rundle D and E? What about a LLama that is clearly in too high or too low of a rundle? The rest of the paper explores how I cleaned up data from LearnedLeague, the method of training the neural network, results, and concluding remarks.

## II. Methods

### A. Cleaning the Data

From the LearnedLeague website, I scraped the end-of-season stats of the entire league from season 91 through 99\. The stats from the files include wins, losses, ties, rundle, and a lot more. For this model, I focused on the stats in Table I, as I thought they were most indicative of a good LLama. The descriptions are directly from the LearnedLeague website.

The number of LLamas and average stats of each rundle can be seen in Table II. Rundle R was not not included because those are for new players to be sorted. In addition, the total number of LLamas per season and the average stats for that season across all rundles are shown in Table III. I intend on using a regression model so instead of using discrete rundles as labels, I set the labels as Real Numbers 1,2,3,4, and 5 for Rundles A,B,C,D, and E respectively. I excised 1000 LLamas from each rundle to set as the test set. In addition, I excluded myself and a handful of friends (JoeK, CalixtoJ, GaylordS, HuberC2) from the training set. The remaining were used as the training set.

**Table I: Statistics Used for Neural Network**

| Statistic | Abbreviation | Description |
| :---- | :---- | :---- |
| Total Correct Answers | TCA | Sum of questions answered correctly in all matches. |
| Points per Correct Answer | PCA | Points per Correct Answer |
| Unforced Points Earned | UfPE | Points earned above minimum for correct answer total |
| Correct Answers Against | CAA | Total number of questions answered correctly by one's opponents in all matches. This is a good absolute measure of how strong one's schedule has been. |
| Defensive Efficiency | DE | The total number of UfPA you could have but did not allow divided by the total number you could have allowed. This measures how stingy your defense is. The higher the number the better; 1.000 is perfect (means you did not give up any UfPA). |
| Most Correct Wrong Answers | MCW | Number of answers submitted which were the Most Common Wrong Answer for its question. |

**Table II: Rundle Sizes and Average Stats**

| Rundle | Number | TCA | PCA | UfPE | CAA | DE | MCW |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A | 28340 | 109.59 | 1.37 | 24.03 | 109.59 | 0.69 | 8.21 |
| B | 30565 | 93.50 | 1.32 | 29.33 | 93.50 | 0.68 | 11.33 |
| C | 46676 | 81.19 | 1.28 | 31.31 | 81.19 | 0.68 | 13.41 |
| D | 61146 | 67.54 | 1.24 | 31.64 | 67.54 | 0.67 | 15.29 |
| E | 64405 | 49.69 | 1.21 | 29.21 | 49.69 | 0.66 | 15.92 |

**Table III: Number of LLamas per Season and Average Stats**

| Season | Number | TCA | PCA | UfPE | CAA | DE | MCW |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 91 | 25076 | 77.66 | 1.29 | 30.26 | 77.66 | 0.66 | 13.33 |
| 92 | 25898 | 72.41 | 1.24 | 28.82 | 72.41 | 0.69 | 13.35 |
| 93 | 26182 | 73.82 | 1.25 | 28.61 | 73.82 | 0.69 | 14.48 |
| 94 | 26948 | 73.80 | 1.27 | 29.55 | 73.80 | 0.67 | 13.20 |
| 95 | 27360 | 68.04 | 1.25 | 29.78 | 68.04 | 0.67 | 15.27 |
| 96 | 28376 | 69.87 | 1.28 | 30.76 | 69.87 | 0.66 | 12.32 |
| 97 | 28826 | 73.73 | 1.27 | 29.58 | 73.74 | 0.67 | 13.81 |
| 98 | 29508 | 75.61 | 1.29 | 30.84 | 75.61 | 0.66 | 13.83 |
| 99 | 30300 | 71.65 | 1.28 | 30.31 | 71.65 | 0.66 | 14.06 |

### B. Training the Neural Network

Machine learning in my opinion is handwavy, so the description of the training model will also be handwavy. Using MATLAB \[1\], I set up a regression neural network with 1 hidden layer of 10 neurons. I input the features mentioned in Table I with the Rundles 1 through 5 as the label. The training used Levenberg-Marquardt backpropagation. The model outputs a rundle estimate as a real number.

The test set was put through the model to evaluate the model’s accuracy. The average error between the test set’s actual rundle and the model’s rundle estimate was \-0.0377 with a standard deviation of 0.39. I suppose that could be better but that is good enough for my book.

## III. Results

### A. Ratings of Friends

The folks that were left out of training were JoeK, CalixtoJ, GaylordS, and HuberC2. Their stats and rundle estimate “R<sub>est</sub>” from the neural network are shown in Tables IV-VII for seasons 91-99. The rundle estimate is any real number but the whole numbers (1,2,3,4,5) refer to the average Rundle A-E LLama respectively. That means the decision points between rundles would be at the half values. For example, if there was a rundle estimate at 4.6, that would be considered Rundle E, whereas an estimate of 4.4 would be Rundle D.

For JoeK, the results from the model match the eye test of his data. Based on the model, his average rating is 4.96, meaning he is an average Rundle E LLama. The TCA is pretty unremarkable and would need to seriously increase the TCA to earn a place Rundle D. As a note, season 91's rundle number was 18 because that was JoeK’s rookie season.

According to the model, CalixtoJ got the highest peak rundle estimate amongst the 4 of us, coming out to be 3.82 in season 94, making him a slightly above average Rundle D LLama. Funny enough, he demoted that year into E from having too many CAA, which is out of his control. On a similar note, in season 96, he had 70 TCA (which was almost double the TCA of JoeK) and the model was still able to correctly guess that he was in Rundle E; this was because his CAA was record low, which most likely to happen in Rundle E. Same thing with his record high CAA in season 94 \- having that high of CAA is more likely to happen in Rundle D and C than Rundle E. Based on his average rundle and average rundle estimate, the model is very close to guessing his rundle.

The stats for GaylordS is unremarkable like JoeK’s, except the fact that she is a full tier above JoeK on a regular basis. Consistent TCA, DE, and CAA keeps her stable in Rundle D. At this point, something very out-of-the-norm is going to have to happen for her to move up or down. The one odd season was season 97, where she had a particularly low CAA. The rundle estimate was 4.6165 meaning that it was slightly more likely to happen in Rundle E than D.

Lastly, we have HuberC2, whose stats lie right in between CalixtoJ and JoeK. Based on his average rundle estimates, he is an above average Rundle E LLama. His TCA is above the total average in Rundle E. Based on his two seasons in Rundle D, his stats show that he was a below average Rundle D LLama. Based on his current stats, it is clear that he can perform at Rundle D but it's a matter of if he can consistently perform at that level.

For all four LLamas, the model was able to consistently guess the LLama’s rundle based on their end of season’s statistics. Of course there were some deviations, but the outliers washed away.

**Table IV: JoeK Season Stats and Model Output**

| Season | TCA | PCA | UfPE | CAA | DE | MCW | Rundle | R<sub>est</sub> |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 91 | 30 | 1.3 | 29 | 47 | 0.4937 | 13 | 18 | 4.9929 |
| 92 | 34 | 1.1176 | 23 | 45 | 0.6897 | 11 | 5 | 5.002 |
| 93 | 38 | 1.2105 | 32 | 43 | 0.7013 | 21 | 5 | 4.9904 |
| 94 | 31 | 1.0968 | 22 | 50 | 0.6628 | 17 | 5 | 5.0161 |
| 95 | 35 | 1 | 21 | 34 | 0.6486 | 20 | 5 | 4.9886 |
| 96 | 31 | 1 | 20 | 59 | 0.701 | 15 | 5 | 4.9629 |
| 97 | 39 | 1.3846 | 34 | 38 | 0.7361 | 14 | 5 | 4.9955 |
| 98 | 54 | 1.1296 | 29 | 57 | 0.6316 | 13 | 5 | 4.724 |
| 99 | 39 | 1.0256 | 21 | 42 | 0.5972 | 16 | 5 | 4.9947 |
| **AVG** | **36.78** | **1.14** | **25.67** | **46.11** | **0.65** | **15.56** | **6.44** | **4.96** |

**Table V: CalixtoJ Season Stats and Model Output**

| Season | TCA | PCA | UfPE | CAA | DE | MCW | Rundle | R<sub>est</sub> |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 91 | 60 | 1.25 | 33 | 71 | 0.6465 | 13 | 4 | 3.929 |
| 92 | 63 | 1.2698 | 30 | 63 | 0.6129 | 17 | 4 | 4.1081 |
| 93 | 61 | 1.2623 | 34 | 72 | 0.6667 | 22 | 4 | 3.8744 |
| 94 | 68 | 1.1765 | 31 | 72 | 0.6889 | 16 | 4 | 3.8252 |
| 95 | 53 | 1.2264 | 29 | 51 | 0.6316 | 15 | 5 | 4.9492 |
| 96 | 70 | 1.1429 | 28 | 47 | 0.7176 | 9 | 5 | 4.9538 |
| 97 | 58 | 1.1379 | 26 | 62 | 0.6705 | 16 | 4 | 4.2518 |
| 98 | 71 | 1.2817 | 35 | 52 | 0.7857 | 16 | 5 | 4.7866 |
| 99 | 66 | 1.2727 | 34 | 72 | 0.72 | 17 | 4 | 3.8312 |
| **AVG** | **63.33** | **1.22** | **31.11** | **62.44** | **0.68** | **15.67** | **4.33** | **4.28** |

**Table VI: GaylordS Season Stats and Model Output**

| Season | TCA | PCA | UfPE | CAA | DE | MCW | Rundle | R<sub>est</sub> |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 91 | 60 | 1.2333 | 36 | 69 | 0.6842 | 18 | 4 | 3.9679 |
| 92 | 60 | 1.3833 | 43 | 71 | 0.7961 | 17 | 4 | 3.9288 |
| 93 | 65 | 1.3538 | 41 | 65 | 0.7475 | 12 | 4 | 4.0236 |
| 94 | 61 | 1.0984 | 26 | 69 | 0.7576 | 10 | 4 | 3.9894 |
| 95 | 54 | 1.463 | 45 | 66 | 0.6481 | 16 | 4 | 4.0944 |
| 96 | 60 | 1.3667 | 37 | 62 | 0.7021 | 10 | 4 | 4.2408 |
| 97 | 55 | 1.2182 | 30 | 58 | 0.7444 | 20 | 4 | 4.6165 |
| 98 | 62 | 1.129 | 27 | 67 | 0.6893 | 12 | 4 | 4.0067 |
| 99 | 65 | 1.2923 | 34 | 68 | 0.6633 | 9 | 4 | 3.9413 |
| **AVG** | **60.22** | **1.28** | **35.44** | **66.11** | **0.71** | **13.78** | **4.00** | **4.09** |

**Table VII: HuberC2 Season Stats and Model Output**

| Season | TCA | PCA | UfPE | CAA | DE | MCW | Rundle | R<sub>est</sub> |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 91 | 51 | 1.2157 | 31 | 63 | 0.7528 | 19 | 4 | 4.3158 |
| 92 | 43 | 1 | 21 | 55 | 0.6452 | 18 | 5 | 4.9336 |
| 93 | 59 | 1.1186 | 24 | 58 | 0.6667 | 26 | 5 | 4.4786 |
| 94 | 58 | 1.2931 | 36 | 51 | 0.6667 | 16 | 5 | 4.9269 |
| 95 | 49 | 1.2449 | 33 | 49 | 0.6989 | 22 | 5 | 4.9715 |
| 96 | 46 | 1.1957 | 26 | 43 | 0.7126 | 19 | 5 | 4.995 |
| 97 | 54 | 1.2037 | 28 | 49 | 0.5955 | 19 | 5 | 4.9649 |
| 98 | 68 | 1.2647 | 35 | 51 | 0.7531 | 18 | 5 | 4.8567 |
| 99 | 54 | 1.3889 | 33 | 62 | 0.6429 | 12 | 4 | 4.3505 |
| **AVG** | **53.56** | **1.21** | **29.67** | **53.44** | **0.68** | **18.78** | **4.78** | **4.75** |

### B. Finding the Outliers

Amongst all LLamas in these seasons, I checked the biggest differences in actual rundle and the rundle estimate. The top 10 absolute value differences are shown in Table VIII. As mentioned earlier, if the rundle estimate is more than 0.5 away from the classification, then that person during that season performed outside of their rundle. Here is a quick explanation behind most of the LLamas in the table:

* SungP:  5 forfeit wins, not included here, lowest CAA. usually indicates the LLama got incredibly lucky. Won the rundle because of it. Had below the median number of CAA
* BarrM played season 55-69 hanging around rundles b and c. He comes back in season 90 in rundle D, and then promotes to rundle A by season 93, meaning he was promoted 3 seasons in a row. My stats only started in season 91, expecting he should be in rundle A, and in just two seasons he kept pace and climbed to rundle A
* NewberyJ seemed to have fallen upwards into B and it shows just eyeballing the stats. Lowest TCA (excluding this person WilliamsK3 who seemed to pretty much forfeit in the entire season without actually forfeiting) and lowest CAA and placed last in the rundle (excluding Williams K3). NewberyJ fell back to earth to Rundle D and seems to be steady there.
* KoeppelD placed into Rundle C after the rookie rundle. Took about 5 more seasons to climb up to rundle A as the network expected based on his rundle c performance.
* AtsalesAE did not have anything crazy. Performance seems to ebb and flow and this was particularly a bad season.
* CrewsCM had way below average CAA and below average TCA. The low CAA kept him in Rundle B for one more season before he demoted down to Rundle C, where he’s been since season 97\.
* SpigelmanG placed in rundle B from his rookie rundle. He then gets last place in Rundle B and Rundle C in the following season. In season 100, he forfeits 24 times and has not played since. In season 95, his rookie season, he got 71 TCA. In the following two seasons he got 47 and 49 TCA. Across the entire league, the average TCA was a (local) minimum (amongst seasons 91-99) in season 95, where the average TCA was 68.04. Very suspicious statistics and doesn’t help that he eventually quit.
* FergusonJ13 and BucherA2 can no longer be found on LearnedLeague.
* MeyerJ seems to hover between rundles B and C. Seems like that season for him was particularly bad.

**Table VIII: Top 10 Biggest Outliers in Descending Order**

| Season | LLama | TCA | PCA | UfPE | CAA | DE | MCW | Rundle | R<sub>est</sub> |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 95 | SungP | 91 | 1.34 | 36 | 69 | 0.79 | 20 | 1 | 3.61 |
| 91 | BarrM | 124 | 1.44 | 26 | 106 | 0.70 | 4 | 3 | 1.02 |
| 96 | NewberyJ | 60 | 1.23 | 33 | 70 | 0.71 | 13 | 2 | 3.96 |
| 91 | KoeppelD | 121 | 1.38 | 16 | 104 | 0.68 | 6 | 3 | 1.05 |
| 95 | AtsalesAE | 69 | 1.19 | 33 | 88 | 0.73 | 14 | 1 | 2.95 |
| 95 | CrewsCM | 63 | 1.32 | 36 | 69 | 0.73 | 16 | 2 | 3.94 |
| 96 | SpigelmanG | 47 | 1.49 | 35 | 73 | 0.54 | 15 | 2 | 3.93 |
| 95 | FergusonJ13 | 41 | 1.24 | 23 | 75 | 0.56 | 22 | 2 | 3.93 |
| 95 | BucherA2 | 45 | 1.29 | 10 | 53 | 0.47 | 3 | 3 | 4.93 |
| 95 | MeyerJ | 68 | 1.26 | 36 | 70 | 0.58 | 17 | 2 | 3.86 |

## IV. Conclusion

I was able to make some sort of model that can predict a LLama’s rundle based on their stats. There isn’t a whole lot of academic rigor coming up with this model but the point of this work was to just get something started and see what came out. Surprisingly enough, the model was relatively accurate and produced some fun results, showing off some wild situations from the past few seasons.

This only scratches the surface when it comes to analyzing this data. Another person \[2\] was able to show correlations between certain question topics. They extended the work by creating a model to predict the gender of the LLama based on their career stats on question topics. I could extend my own work by including question categories as their own specific feature into the model. The question categories are not evenly distributed throughout my career, and even though I have not confirmed it, I presume that the distribution varies season to season. This would entail a significant amount of data scraping that I probably would not be able to do on my own.

I did not include all the extensive stats from LearnedLeague itself mainly because a handful of them are redundant. However, another direction I can go is to look for new meaningful metrics to include in the model. A fellow LLama \[3\] made comments on calculating “win expectancy” and, in turn, how lucky or unlucky a LLama is. CAA gives us part of the story but like SungP, his streak of forfeit wins in a rundle where forfeits are uncommon really sent him upwards.

Lastly, I think exploring if the relationship between certain statistics can provide more context. For example, it seems like that having higher TCA would indicate a higher rundle, but the model showed that CAA paired with the TCA is more telling of the rundle than the TCA alone. For CalixtoJ’s seasons 94 and 96, his (TCA, CAA) were (68, 72\) and (70, 47\) respectively. For (68,72), the rundle estimate was 3.8 and for (70,47), his rundle estimate was 4.9. This was just one example of how two statistics together can affect the rundle estimate and I am sure that there can be a lot more pairings to uncover.

## V. References

1. [https\://www\.mathworks.com/help/deeplearning/ref/network.train.html](https://www.mathworks.com/help/deeplearning/ref/network.train.html)
2. [https\://toddwschneider.com/posts/statistical-analysis-of-learnedleague-trivia-competition](https://toddwschneider.com/posts/statistical-analysis-of-learnedleague-trivia-competition)
3. [https\://learnedleague.com/viewtopic.php?f=3\&t=5250](https://learnedleague.com/viewtopic.php?f=3&t=5250)
