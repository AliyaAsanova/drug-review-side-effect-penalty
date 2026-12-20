# Supplementary File S1 – Annotation guideline for the side-effect lexicon validation

**Task.** For each review and each of the 21 side effects, mark **1** if the review reports that side effect
as an **adverse effect of the reviewed drug**, and **0** otherwise. Read the whole review, the drug name and
the condition before labelling. Do not look at any lexicon output.

## The 21 side effects (code – what counts)
| Code | Side effect | Includes |
|---|---|---|
| wg | Weight gain | gained weight, put on pounds, “gained 10 lbs” |
| nau | Nausea | nausea, nauseous, queasy, sick to my stomach |
| hea | Headache | headache, migraine caused by the drug |
| fat | Fatigue / drowsiness | tired, exhausted, drowsy, sleepy, lethargic, “like a zombie” |
| ins | Insomnia | cannot sleep, trouble sleeping, waking up at night, “kept me up” |
| diz | Dizziness | dizzy, light-headed, vertigo |
| anx | Anxiety / panic | new or worse anxiety, nervousness, panic attacks |
| moo | Mood swings / irritability | mood swings, moody, irritable, angry, crying spells, emotional |
| dep | Depression | depressed mood, low mood, suicidal thoughts caused by the drug |
| acn | Acne | acne, breakouts, pimples, cystic acne |
| ble | Bleeding / spotting | spotting, breakthrough bleeding, heavy or prolonged bleeding |
| cra | Cramps | menstrual or abdominal cramps, muscle cramps |
| lib | Low libido | low/no/decreased sex drive or libido |
| hai | Hair loss | hair loss, hair thinning, hair falling out |
| dry | Dry mouth | dry mouth, cotton mouth |
| ras | Rash / itching | rash, hives, itching |
| dia | Diarrhoea | diarrhoea, loose stools |
| con | Constipation | constipation |
| vom | Vomiting | vomiting, throwing up, threw up |
| swe | Sweating | sweating, night sweats, hot flashes |
| pal | Palpitations | palpitations, racing or pounding heart |

## Do NOT count (mark 0)
1. **Negated or absent effects** – “no weight gain”, “I haven’t had any nausea”, “without headaches”.
2. **Symptoms of the treated condition** – anxiety in a review of an anxiety drug, acne in a review of an acne
   treatment, headache in a review of a migraine drug – unless the reviewer clearly says the drug made it *worse*
   or caused a *new* episode as a side effect.
3. **Effects of another drug** the reviewer took before or alongside.
4. **Withdrawal or discontinuation symptoms** after stopping the drug.
5. **Hypothetical or feared effects** – “I was worried I would gain weight”, “the leaflet lists nausea”.
6. **Improvement** – “my sex drive is back”, “sleeping better now”.

## Do count (mark 1)
- Effects that appeared and later went away (“nausea for the first week”).
- Mild effects, if the reviewer attributes them to the drug.
- Effects mentioned in passing (“apart from some spotting it is great”).

## Edge cases
- If it is unclear whether the effect is caused by the drug, mark 1 only if the reviewer links it to the drug.
- One review can have several side effects marked 1.
- Use the *notes* column for anything you are unsure about.
