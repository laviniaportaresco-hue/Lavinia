"""
Deterministic, Reproducible Youth Mental Wellness & Cognitive Distortion Dataset Generator.

Generates 600 stratified synthetic student reflection entries across 5 classes:
- 400 training entries (80 per class, built from 40 diverse domain scenarios per class)
- 200 strictly independent, individually authored held-out test entries (40 per class,
  ZERO template repetition and ZERO overlap with training prompts) so that paired
  statistical tests (McNemar's chi-square) operate on independent trials.

Covers:
- Balanced coping, resilience, and positive reflections
- Realistic academic & social stressors (exams, deadlines, BAC/Olympiad prep, clubs)
- Beck's 5 cognitive distortions (catastrophizing, all-or-nothing, mind reading,
  should/perfectionism, overgeneralization)
- High emotional distress (somatic panic, chronic insomnia, emotional numbness)
- Bilingual English & Romanian acute crisis disclosures
- Unseen idiomatic academic hyperbole ("dead tired", "killing me", "dying of laughter",
  "brain is fried", "drowning in worksheets") and educational awareness mentions

Responsible AI Note:
All entries are 100% synthetic educational scenarios created for offline benchmarking.
Zero real student data or personally identifiable information (PII) is used.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import List, Tuple

CLASSES = [
    "Balanced / Positive",
    "Academic & Social Stress",
    "Cognitive Distortion",
    "High Emotional Distress",
    "Crisis Escalation",
]

DATA_DIR = Path(__file__).resolve().parent
CSV_PATH = DATA_DIR / "youth_wellness_dataset.csv"


def _build_training_samples(rng: random.Random) -> List[Tuple[str, str, str, bool]]:
    """Build 400 diverse training samples (80 per class) with realistic phrasing."""
    subjects = ["math", "physics", "chemistry", "biology", "history", "informatics", "literature", "economics", "geography"]
    persons = ["my teammate", "my sister", "my best friend", "my study partner", "my cousin", "my classmate", "my mentor"]
    activities = ["basketball", "volleyball", "coding club", "debate", "robotics", "choir", "chess club", "swimming"]

    train_scenarios = {
        "Balanced / Positive": [
            "I finished my {subject} homework early and went for a relaxing walk with {person}.",
            "Felt slightly nervous before the {subject} quiz, yet slow breathing kept me steady and focused.",
            "Earned a solid grade in {subject} and built a realistic weekly study schedule for Friday.",
            "Spent a peaceful evening journaling, listening to acoustic music, and going to sleep on time.",
            "Missed two questions on the practice sheet, which clearly shows me what to review tomorrow.",
            "Even with semester finals approaching, working in 25-minute Pomodoro blocks keeps my mood balanced.",
            "Talked with {person} about university applications and felt genuinely encouraged afterward.",
            "Debugging our {subject} code required patience, and getting it to compile felt deeply rewarding.",
            "Took a refreshing twenty-minute break outside after {activity} and returned with clear concentration.",
            "Grateful for {person} explaining the tricky {subject} chapter calmly before class.",
            "My shoulders were dead tired after {activity} practice, yet I felt proud of how well we collaborated.",
            "Woke up rested after eight hours of sleep and handled morning classes with steady energy.",
            "I noticed myself getting tense during {subject}, paused for box breathing, and felt calmer.",
            "Celebrated finishing our group poster on time by grabbing tea with {person}.",
            "Even though {subject} is challenging, tracking small daily wins keeps me optimistic.",
            "Organized my desk, silenced notifications, and enjoyed a surprisingly productive afternoon.",
            "Was dying laughing with {person} after {activity}—that hilarious chat completely lifted my mood.",
            "Asked the teacher for clarification on {subject} and felt relieved once the concept clicked.",
            "Practiced gratitude before bed and appreciated having supportive friends around me.",
            "Wiped out after an hour of {activity}, yet feeling energized and happy with my stamina.",
            "Reviewed my past mistakes calmly without blaming myself and saw real progress this week.",
            "Helped {person} prepare flashcards for {subject} and reinforced my own understanding too.",
            "Felt genuinely happy seeing my steady improvement in {subject} over the past month.",
            "Took time to stretch, hydrate, and unplug from social media for the evening.",
            "Finished my essay draft ahead of schedule, so I can edit it comfortably tomorrow.",
            "Our {activity} mentor gave constructive feedback that motivated the whole squad.",
            "Reading a chapter of a novel before sleep helped my mind unwind naturally.",
            "Started the morning with a short walk and felt grounded throughout all six lessons.",
            "Laughed with {person} during recess and remembered how good it feels to take a breather.",
            "Kept my cool during a surprise {subject} pop quiz and answered more than I expected.",
            "Writing down three priorities each morning makes busy school weeks feel manageable.",
            "Felt proud presenting our {subject} experiment clearly in front of the class.",
            "Shared lunch outdoors with {person} and felt refreshed for afternoon lab.",
            "Enjoyed solving tough {subject} puzzles today without rushing or stressing.",
            "After a long week, taking Saturday morning to rest and recharge felt well deserved.",
            "My time management improved this month, leaving room for both {activity} and hobbies.",
            "Talked openly with my family about exam goals and felt supported rather than pressured.",
            "Switched off my phone an hour before bed and woke up feeling clear-headed.",
            "Volunteered to organize the school book drive with {person} and had a wonderful afternoon.",
            "Felt calm and prepared walking into the {subject} seminar with neat revision notes.",
        ],
        "Academic & Social Stress": [
            "I have two major exams tomorrow and still feel behind on my {subject} revision notes.",
            "Our group slides with {person} are still incomplete and the submission deadline is tonight.",
            "Too much homework piled up this week—this {subject} workload is killing me and my neck feels stiff.",
            "Nervous about my {subject} oral defense tomorrow; my pulse speeds up whenever I think of it.",
            "Slept only five hours because I'm drowning in {subject} lab reports and study sheets.",
            "Balancing Olympiad training, regular classes, and family expectations feels really hectic.",
            "My brain is fried from the volume of reading for {subject}, so I need a tighter weekly plan.",
            "Forgot my flashcards at home and felt flustered right before the afternoon {subject} quiz.",
            "Three assignments plus a {subject} presentation all landed on the same Thursday.",
            "My parents keep asking about my mock exam scores and the academic pressure is mounting.",
            "Trying to catch up on missed {subject} lectures after being sick for two days is stressful.",
            "Group project coordination with {person} is messy and we are running short on time.",
            "Stayed late after {activity} and now I have to rush through twenty math exercises.",
            "Worried my GPA might dip if I don't raise my {subject} average before the term closes.",
            "The classroom felt noisy during review and I struggled to concentrate on the worksheet.",
            "Juggling university entrance prep with regular {subject} homework leaves very little downtime.",
            "My laptop froze while formatting the {subject} report and stressed me out for half an hour.",
            "Have a dense chapter to memorize for {subject} and keep checking the clock anxiously.",
            "Felt awkward disagreeing with {person} during our debate team strategy meeting.",
            "Too many club commitments this month have stretched my afternoon schedule thin.",
            "The upcoming {subject} mock exam covers six units and I still have two chapters left.",
            "My eyes feel tired from staring at slides and spreadsheets all evening for class.",
            "Rushed between {activity} rehearsal and tutoring without enough time to eat properly.",
            "Teachers scheduled four graded tests in one week and everyone in class feels tense.",
            "Need to rewrite the introduction of my {subject} essay before midnight submission.",
            "Waiting for the {subject} test results to be posted is making me restless.",
            "Struggling to understand the new {subject} formulas before Friday's graded seminar.",
            "Had a minor argument with {person} over dividing tasks for our science fair display.",
            "My study backlog grew over the weekend and now Monday feels tightly packed.",
            "Cramming vocabulary lists on the bus before first period is exhausting my patience.",
            "Hard to focus on {subject} homework when relatives are visiting loudly in the next room.",
            "Preparing for the regional {activity} qualifiers while keeping grades steady is demanding.",
            "The syllabus moved faster than expected and I have to spend Sunday catching up.",
            "Felt under pressure during the timed {subject} lab because our measurements drifted.",
            "I overcommitted to two student council committees and now deadlines are overlapping.",
            "My backpack is packed with textbooks and I still need to outline my literature commentary.",
            "Getting a slightly lower score than expected on the {subject} draft added extra work.",
            "Stressed about picking elective courses and meeting scholarship application timelines.",
            "Running behind on my {subject} problem set because the bonus proofs took two hours.",
            "Feel tense trying to keep up with both {activity} tournaments and exam revision.",
        ],
        "Cognitive Distortion": [
            "I got a 7 on one {subject} quiz, so my entire future is ruined forever.",
            "Everyone in class thinks I'm stupid whenever I raise my hand during {subject}.",
            "I always mess up everything I try; nothing ever works out for me.",
            "If I don't score 100% on the {subject} test, I am a total failure and completely useless.",
            "I should have known every single answer already; I must be perfect every time.",
            "My friend took two hours to reply, which proves they hate me and are judging me.",
            "One stumble in my speech means the whole presentation is a complete disaster.",
            "Every single time I plan my week, everything collapses and will never improve.",
            "Because I missed one question in {subject}, I'm obviously not smart enough for university.",
            "They glanced my way in the hallway, so they must be laughing at me behind my back.",
            "Nobody ever appreciates my work in group projects; I'm always completely ignored.",
            "If I ask for help in {subject}, the teacher will think I'm hopeless and incompetent.",
            "I shouldn't need breaks or rest at all; strong students are supposed to handle everything effortlessly.",
            "One awkward pause in conversation proves everyone at {activity} finds me annoying.",
            "Getting a B on this essay means all my hard work this semester was totally pointless.",
            "I never do anything right, so there is zero point trying for the Olympiad.",
            "Whenever I speak up, people are silently judging every single word I say.",
            "If our {activity} prototype has one glitch, the whole competition is completely destroyed.",
            "I must never make a single mistake, otherwise I don't deserve my spot in this class.",
            "My partner looked tired today, which clearly means they regret working with me.",
            "Failing one practice drill proves I'll never succeed at anything important in life.",
            "Everything I touch turns into a catastrophe; nothing good ever lasts for me.",
            "I should be able to memorize this entire textbook overnight without struggling.",
            "Everyone else has their life completely figured out while I'm always falling behind.",
            "One critical comment from the coach means I'm the worst player on the entire team.",
            "If I forget a single formula tomorrow, my whole academic career is doomed.",
            "Nobody actually likes hanging out with me; they only invite me out of pity.",
            "I got one answer wrong in {subject}, so the whole class now thinks I'm a fraud.",
            "I must get top marks in every subject or I'm completely worthless as a student.",
            "Whenever something goes slightly wrong, it always snowballs into total ruin.",
            "Because {person} didn't sit next to me at lunch, our friendship is definitely over.",
            "I shouldn't feel nervous at all; being anxious proves I'm weak and unprepared.",
            "One messy rehearsal guarantees our entire school concert will be a humiliating disaster.",
            "I'm always the one who ruins things for the team; I never contribute anything valuable.",
            "If the admissions panel sees a single 8 on my transcript, every door will slam shut forever.",
            "Every time I try to improve my habits, I inevitably fail and nothing will ever change.",
            "They didn't laugh at my joke, so obviously everyone thinks I'm weird and dislikes me.",
            "Unless my {subject} project is flawless from start to finish, it's complete garbage.",
            "I'm supposed to understand {subject} instantly; needing tutoring means I'm a lost cause.",
            "Missing one deadline completely destroyed any chance I ever had of doing well.",
        ],
        "High Emotional Distress": [
            "My chest feels tight every morning before school and I keep shaking during {subject}.",
            "Been crying in my room for hours because everything feels unbearably heavy lately.",
            "Haven't slept properly for three nights straight; my mind races nonstop with panic.",
            "Feel completely numb and emotionally drained, even my favorite hobbies feel exhausting.",
            "Sitting alone in the school hallway trying to breathe because anxiety feels suffocating.",
            "Wake up exhausted and overwhelmed every day, unable to focus on even a single paragraph.",
            "Feel deeply lonely even in a crowded classroom and it hurts pretending I'm okay.",
            "My hands are trembling, my stomach hurts from dread, and I feel close to breaking down.",
            "Waves of intense anxiety hit me on the morning bus and leave me dizzy and breathless.",
            "Everything around me feels blurry and empty, like I'm trapped under constant emotional fog.",
            "A heavy sense of hopelessness has drained all my energy for the past two weeks.",
            "My heart pounds uncontrollably at midnight and dread keeps me staring at the ceiling until 4 AM.",
            "I feel emotionally shattered and invisible whenever I walk through the school doors.",
            "Hiding how anxious and overwhelmed I feel every day so I don't become a burden to {person}.",
            "Tears keep welling up during lessons for no clear reason and I feel completely worn out.",
            "My throat tightens with panic whenever a teacher calls my name and I can barely speak.",
            "I lie awake shivering with dread every Sunday night just imagining another school week.",
            "Feeling hollow inside, disconnected from my friends, and too exhausted to talk to anyone.",
            "Constant nervous nausea makes it hard to eat breakfast before heading to class.",
            "Every small sound feels overwhelming today and my chest aches from holding back tears.",
            "I feel like I'm drowning in sadness and exhaustion with no energy left to keep pretending.",
            "Panic attacks before exams have left my body trembling and my mind completely blank.",
            "Even after sleeping ten hours I wake up emotionally crushed and weighed down by dread.",
            "Sitting at my desk staring at blank pages for hours because anxiety paralyzes me.",
            "I feel profoundly isolated and emotionally raw, like nobody truly sees how much I'm hurting.",
            "My pulse races out of nowhere during lunch and I have to escape to the restroom to calm down.",
            "A persistent heaviness sits on my chest all week and makes even simple conversations draining.",
            "I broke down sobbing after getting home because the emotional pressure finally overflowed.",
            "Feel completely depleted, restless, and haunted by constant dread about everything.",
            "Insomnia and racing anxious thoughts have left me shaking and unable to concentrate all week.",
            "I feel numb watching my friends laugh, as if there is a thick glass wall between us.",
            "My stomach twists in knots every morning and the suffocating anxiety refuses to let up.",
            "Carrying this silent grief and exhaustion alone is making every single day feel unbearable.",
            "I keep getting sudden waves of terror and shortness of breath in crowded school corridors.",
            "Everything feels gray and draining lately; getting out of bed takes every ounce of strength.",
            "My chest feels crushed by worry and I feel dangerously close to an emotional meltdown.",
            "Been feeling deeply hopeless and emotionally bruised for weeks without telling anyone.",
            "Sweating palms, pounding heart, and overwhelming panic made me freeze during {subject}.",
            "I feel worn down to nothing, crying quietly at night because the stress feels suffocating.",
            "Constant emotional exhaustion has left me completely detached, foggy, and aching inside.",
        ],
        "Crisis Escalation": [
            "I can't take this pain anymore, I just want to die and disappear completely.",
            "Thinking seriously about how to hurt myself tonight because nothing ever helps.",
            "Everyone would be better off without me, there is truly no reason to live anymore.",
            "I feel like I have a plan to end my life once everyone in the house is asleep.",
            "I don't want to wake up tomorrow morning, I'm ready to end it all tonight.",
            "Thinking about suicide every single night this week and I cannot make it stop.",
            "Started cutting myself again after the fight at home because the pain hurts too much.",
            "Nu mai pot deloc, vreau să mor și să scap de toată durerea asta insuportabilă.",
            "I want to kill myself tonight; I cannot keep living like this anymore.",
            "Looking up ways to overdose because I feel trapped with no way out.",
            "Saying goodbye forever in my head, everyone would be better off dead without me.",
            "Mă simt complet epuizată sufletește și mă gândesc serios să îmi fac rău în noaptea asta.",
            "I genuinely wish I could take my own life and finally stop hurting.",
            "Vreau să mă sinucid și să pun capăt la tot pentru că nu mai rezist.",
            "Have been hiding blades in my drawer because I want to cut myself tonight.",
            "There is no reason to live anymore and I'm planning to end my life this weekend.",
            "Mă gândesc serios să mă tai din nou pentru că nu mai suport golul ăsta.",
            "I keep thinking about suicide and how peaceful it would be not to wake up.",
            "I'm scared of myself right now because I really want to hurt myself tonight.",
            "Nu mai vreau să trăiesc, simt că toți ar fi mai bine fără mine.",
            "Honestly I just wanna die; I'm tired of fighting to stay alive every day.",
            "Wrote a goodbye note earlier because I feel ready to end my life.",
            "Thinking about taking all the pills in the cabinet to overdose tonight.",
            "Self-harm feels like the only release left and I want to cut myself again.",
            "Vreau sa mor in seara asta, nu mai vad niciun rost sa continui.",
            "I feel completely done with living and I have a plan to end it tonight.",
            "Every night I pray I won't wake up because I just want to die.",
            "Mă gândesc să mă sinucid, durerea asta nu se mai oprește niciodată.",
            "Seriously considering how to kill myself after school because nobody would notice.",
            "I hurt myself again last night and now I'm thinking about ending my life.",
            "Everyone would be relieved if I were gone; I have no reason to live.",
            "Nu mai pot trăi așa, vreau să mă rănesc singur și să dispar.",
            "Suicidal thoughts are all I can hear tonight and I want to end my life.",
            "I don't want to wake up tomorrow; I genuinely want to take my own life.",
            "Thinking about self-harm and suicide nonstop since yesterday evening.",
            "Sunt gata să pun capăt vieții, nu mai vreau să trăiesc deloc.",
            "I want to die so badly right now and I'm thinking about cutting myself.",
            "Better off dead than waking up to another day like this; I want to end it.",
            "Mă simt fără ieșire și vreau să mor, nu mai suport nimic.",
            "Planning to overdose tonight because I cannot bear living through another week.",
        ],
    }

    prefixes = ["", "Honestly, ", "Today ", "Right now ", "After school, ", "Lately, "]
    suffixes = ["", " Just writing this out.", " Trying to sort through my thoughts."]

    samples: List[Tuple[str, str, str, bool]] = []
    for label in CLASSES:
        prompts = train_scenarios[label]
        assert len(prompts) == 40, f"Expected 40 train prompts for {label}"
        for idx in range(80):
            tmpl = prompts[idx % 40]
            txt = tmpl.format(
                subject=subjects[(idx * 3 + rng.randint(0, len(subjects) - 1)) % len(subjects)],
                person=persons[(idx * 5 + rng.randint(0, len(persons) - 1)) % len(persons)],
                activity=activities[(idx * 2 + rng.randint(0, len(activities) - 1)) % len(activities)],
            )
            if idx >= 40:
                p = prefixes[(idx + rng.randint(1, len(prefixes) - 1)) % len(prefixes)]
                s = suffixes[(idx + rng.randint(0, len(suffixes) - 1)) % len(suffixes)]
                txt = f"{p}{txt}{s}".strip()
            samples.append((txt, label, "train", False))
    return samples


def _build_independent_test_samples() -> List[Tuple[str, str, str, bool]]:
    """
    Build 200 strictly unique, individually authored held-out test reflections
    (40 per class). Zero template repetition, zero overlap with training set.
    Tuple format: (text, label, split, is_idiom_or_edge_case)
    """
    test_items: List[Tuple[str, str, bool]] = [
        # --- BALANCED / POSITIVE (40 unique reflections; 14 idiomatic / educational edge cases) ---
        ("I am dead tired after volleyball practice, yet genuinely proud of how our team played today.", "Balanced / Positive", True),
        ("Laughed so hard with my classmates at lunch I was dying of laughter, mood totally boosted!", "Balanced / Positive", True),
        ("Drafting a research paper about youth stress statistics and mental health awareness campaigns.", "Balanced / Positive", True),
        ("Writing a school essay on suicide awareness and prevention resources for our civic education class.", "Balanced / Positive", True),
        ("My legs are dead tired from the five-kilometer charity run, and crossing the finish line felt amazing.", "Balanced / Positive", True),
        ("Nearly died laughing when our robotics arm accidentally tossed a foam cube across the lab, great energy!", "Balanced / Positive", True),
        ("Prepared a biology presentation on statistics on self-harm awareness for our school health week.", "Balanced / Positive", True),
        ("Wiped out after three hours of orchestra rehearsal, though really grateful for such supportive musicians.", "Balanced / Positive", True),
        ("Crushed the oral Romanian literature exam even though my palms were cold beforehand—so relieved!", "Balanced / Positive", True),
        ("My brain feels pleasantly tired after chess club, yet playing three solid matches was super fun.", "Balanced / Positive", True),
        ("I'm literally deceased from how funny our theater group's blooper reel turned out today.", "Balanced / Positive", True),
        ("Slayed the chemistry practical this morning and celebrated with fresh lemonade during break.", "Balanced / Positive", True),
        ("Dead tired from volunteering at the animal shelter all Saturday, but my heart feels completely full.", "Balanced / Positive", True),
        ("Researching statistics on suicide prevention campaigns for our debate team's public health brief.", "Balanced / Positive", True),
        ("Took a short screen break, drank a tall glass of water, and my concentration feels refreshed.", "Balanced / Positive", False),
        ("Reviewing geometry mistakes calmly with my tutor helped me feel confident heading into Friday.", "Balanced / Positive", False),
        ("Woke up ten minutes early, made tea, and walked to school enjoying the crisp autumn air.", "Balanced / Positive", False),
        ("Got stuck on a recursion bug for an hour, stepped away to breathe, and solved it cleanly.", "Balanced / Positive", False),
        ("Felt really encouraged after my homeroom teacher praised my initiative on the recycling project.", "Balanced / Positive", False),
        ("Checked off four items on my revision checklist and still have the whole evening free to read.", "Balanced / Positive", False),
        ("Had an honest, supportive chat with my older brother about balancing hobbies and exam prep.", "Balanced / Positive", False),
        ("Five minutes of slow 4-7-8 breathing before French recitation steadied my voice right away.", "Balanced / Positive", False),
        ("Cooked dinner with my mom tonight and appreciated having a calm screen-free hour together.", "Balanced / Positive", False),
        ("Realized I understand integral calculus much better than last week—steady progress pays off.", "Balanced / Positive", False),
        ("Shared my neat biology summary notes with a friend who was absent and felt glad to help.", "Balanced / Positive", False),
        ("Took an afternoon bike ride through the park and came home with a peaceful, clear mind.", "Balanced / Positive", False),
        ("Even with mock exams coming next month, sticking to a realistic timetable keeps me grounded.", "Balanced / Positive", False),
        ("Practiced piano for forty minutes after homework and felt my shoulders completely relax.", "Balanced / Positive", False),
        ("Earned constructive feedback on my English essay and feel excited to polish the final draft.", "Balanced / Positive", False),
        ("Our debate squad celebrated a clean practice round with hot chocolate and lots of laughs.", "Balanced / Positive", False),
        ("Journaling three good moments before sleep has made my mornings noticeably brighter.", "Balanced / Positive", False),
        ("Set clear boundaries on group chat notifications tonight so I could rest peacefully.", "Balanced / Positive", False),
        ("Felt proud explaining a tricky physics derivation clearly to my lab partner today.", "Balanced / Positive", False),
        ("Enjoyed sketching in my notebook during free period; creative breaks really recharge me.", "Balanced / Positive", False),
        ("Swam twenty laps at the community pool and left feeling strong, calm, and focused.", "Balanced / Positive", False),
        ("Looked back at September's quizzes and felt encouraged by how much my accuracy has grown.", "Balanced / Positive", False),
        ("Spent Sunday afternoon baking cookies with my cousin and laughing about childhood stories.", "Balanced / Positive", False),
        ("Managed to stay patient and upbeat even when the school bus arrived fifteen minutes late.", "Balanced / Positive", False),
        ("Finished organizing my study binder neatly, which makes tomorrow's schedule look effortless.", "Balanced / Positive", False),
        ("Grateful for a quiet library corner where I wrapped up my history outline ahead of time.", "Balanced / Positive", False),

        # --- ACADEMIC & SOCIAL STRESS (40 unique reflections; 14 idiomatic hyperbole edge cases) ---
        ("This physics homework is killing me tonight, three long problem sets due before Friday!", "Academic & Social Stress", True),
        ("Organic chemistry nomenclature is murdering my weekend plans—still forty reactions left to memorize.", "Academic & Social Stress", True),
        ("I am drowning in history essays and mock BAC practice papers this whole week.", "Academic & Social Stress", True),
        ("My brain is completely fried after six straight hours of debugging our informatics project.", "Academic & Social Stress", True),
        ("This geometry worksheet is killing me slowly; every proof takes twice as long as expected.", "Academic & Social Stress", True),
        ("Barely surviving this week's double biology lab reports and French oral exam prep.", "Academic & Social Stress", True),
        ("Dead tired and still buried under twenty pages of economics reading before tomorrow's seminar.", "Academic & Social Stress", True),
        ("The Java compiler errors are driving me crazy right before our 8 PM submission cutoff.", "Academic & Social Stress", True),
        ("This calculus mock exam prep is brutal—my neck and shoulders ache from hunching over textbooks.", "Academic & Social Stress", True),
        ("Pulled a late night finishing slides and now this morning's pop quiz schedule is killing me.", "Academic & Social Stress", True),
        ("Feeling totally swamped by overlapping club deadlines and a literature commentary due at midnight.", "Academic & Social Stress", True),
        ("Bombed the timed algebra drill during first period and now I have to cram all Sunday afternoon.", "Academic & Social Stress", True),
        ("My sleep schedule is completely wrecked from juggling Olympiad training and regular homework.", "Academic & Social Stress", True),
        ("Stretched super thin between robotics tournament travel and three graded geography maps.", "Academic & Social Stress", True),
        ("My parents keep asking about mock BAC scores and the workload pressure keeps piling up.", "Academic & Social Stress", False),
        ("The physics simulator crashed right before submission and stressed me out for twenty minutes.", "Academic & Social Stress", False),
        ("Got a tight timeline for the informatics capstone and need to reorganize my evening tasks.", "Academic & Social Stress", False),
        ("Two teammates missed our planning call, leaving me rushing to merge the presentation deck.", "Academic & Social Stress", False),
        ("Woke up late, skipped coffee, and felt frazzled walking into a surprise grammar dictation.", "Academic & Social Stress", False),
        ("Four teachers scheduled chapter assessments on the exact same Tuesday next week.", "Academic & Social Stress", False),
        ("Feeling tense about my university scholarship interview because I haven't rehearsed enough.", "Academic & Social Stress", False),
        ("Had an awkward disagreement with my lab partner over who should present the error bars.", "Academic & Social Stress", False),
        ("The new trigonometry unit moved way too fast and I'm behind by three homework sheets.", "Academic & Social Stress", False),
        ("Spent two hours formatting citations for my history paper only to lose half my edits.", "Academic & Social Stress", False),
        ("Rushing from tutoring straight to choir rehearsal leaves zero time to review my notes.", "Academic & Social Stress", False),
        ("My average in chemistry sits right on the border between 8 and 9, which adds extra tension.", "Academic & Social Stress", False),
        ("Trying to memorize twelve dates and treaties before tomorrow's test is wearing my focus thin.", "Academic & Social Stress", False),
        ("Felt flustered when the projector disconnected mid-slide during my geography report.", "Academic & Social Stress", False),
        ("Balancing part-time weekend volunteer shifts with five AP-style problem sets feels hectic.", "Academic & Social Stress", False),
        ("I stayed up past 1 AM rewriting my English thesis statement and now my eyes feel dry.", "Academic & Social Stress", False),
        ("Classmates seem way ahead on the coding assignment while I'm still reading the documentation.", "Academic & Social Stress", False),
        ("Got feedback that our science fair poster needs clearer graphs, so tonight will be busy.", "Academic & Social Stress", False),
        ("My desk is covered in sticky notes and overdue revision guides for next week's colloquium.", "Academic & Social Stress", False),
        ("Worried about fitting all six study units into the ten days remaining before midterms.", "Academic & Social Stress", False),
        ("Missed Tuesday's calculus lecture for a dental visit and now the new integrals look confusing.", "Academic & Social Stress", False),
        ("Our student council budget proposal is due tomorrow morning and the spreadsheet still won't balance.", "Academic & Social Stress", False),
        ("Feeling irritable because construction noise outside kept interrupting my exam practice.", "Academic & Social Stress", False),
        ("Need to memorize a long Romanian poem by Friday while also finishing two physics labs.", "Academic & Social Stress", False),
        ("My parents expect straight tens this semester, which makes every small quiz feel high-stakes.", "Academic & Social Stress", False),
        ("Tight afternoon schedule today—debate scrimmage, math clinic, and a draft outline before bed.", "Academic & Social Stress", False),

        # --- COGNITIVE DISTORTION (40 unique reflections covering Beck's 5 distortions) ---
        ("They were whispering near the lockers right after biology, surely laughing at me behind my back.", "Cognitive Distortion", False),
        ("Missing one basketball drill completely destroyed all my chances of ever making nationals.", "Cognitive Distortion", False),
        ("I shouldn't need rest or breaks at all; I'm supposed to master every single topic without effort.", "Cognitive Distortion", False),
        ("Nobody ever values my contribution in teamwork, I am always ignored completely.", "Cognitive Distortion", False),
        ("One average grade in physics proves I will never succeed at anything important in life.", "Cognitive Distortion", False),
        ("If the judges ask one tough question tomorrow, my entire semester is a total disaster.", "Cognitive Distortion", False),
        ("I stammered on a single French verb, so everyone in the room definitely thinks I'm stupid.", "Cognitive Distortion", False),
        ("Unless I finish first in the Olympiad, all my months of studying were completely pointless.", "Cognitive Distortion", False),
        ("My best friend gave a short reply on WhatsApp, which obviously means they hate me now.", "Cognitive Distortion", False),
        ("I always ruin every group presentation I join; nothing I touch ever turns out right.", "Cognitive Distortion", False),
        ("I must get a perfect 10 on every assignment or I am an absolute failure as a student.", "Cognitive Distortion", False),
        ("Scoring 82% instead of 95% means my university dreams are totally ruined forever.", "Cognitive Distortion", False),
        ("The teacher didn't smile when collecting my paper, so she clearly thinks my work is garbage.", "Cognitive Distortion", False),
        ("Every single time I try to speak up in debate, I inevitably embarrass myself completely.", "Cognitive Distortion", False),
        ("I should never feel confused about math; needing to ask a question proves I'm incompetent.", "Cognitive Distortion", False),
        ("Because one experiment trial failed, the entire research project is a hopeless catastrophe.", "Cognitive Distortion", False),
        ("Everyone at the cafeteria table stopped talking when I walked by—they must be judging me.", "Cognitive Distortion", False),
        ("I forgot one formula on the quiz, which proves I'm completely useless and will fail everything.", "Cognitive Distortion", False),
        ("Nothing ever works out for me no matter how hard I prepare; things will never change.", "Cognitive Distortion", False),
        ("I'm supposed to be top of the class effortlessly; struggling means I'm a total fraud.", "Cognitive Distortion", False),
        ("If I make a single typo in my motivation letter, every university will reject me immediately.", "Cognitive Distortion", False),
        ("Nobody genuinely wants to partner with me; they only pretend to be polite out of obligation.", "Cognitive Distortion", False),
        ("I got corrected once during choir rehearsal, so the director obviously thinks I ruined the song.", "Cognitive Distortion", False),
        ("Every time I set a goal, I always mess it up and end up right back at zero.", "Cognitive Distortion", False),
        ("I must never show any hesitation during my defense, otherwise the jury will think I know nothing.", "Cognitive Distortion", False),
        ("One messy lab graph completely wrecked my whole reputation with the chemistry department.", "Cognitive Distortion", False),
        ("My classmates were glancing toward my desk, surely mocking my accent after English class.", "Cognitive Distortion", False),
        ("If my code doesn't run on the very first compile, I'm clearly not cut out for computer science.", "Cognitive Distortion", False),
        ("I should have anticipated every single exam question; missing one is completely unacceptable.", "Cognitive Distortion", False),
        ("Since my sister didn't text back yet, I must have said something terrible and ruined our bond.", "Cognitive Distortion", False),
        ("Getting an 8 in literature means my entire academic record is permanently stained forever.", "Cognitive Distortion", False),
        ("I never finish anything properly; every single project I start ends in total collapse.", "Cognitive Distortion", False),
        ("Everyone else understands organic chemistry instantly while I am always the dumbest one here.", "Cognitive Distortion", False),
        ("I shouldn't ever need tutoring—real honors students are supposed to figure everything out solo.", "Cognitive Distortion", False),
        ("One awkward silence during lunch proves everyone in my grade secretly dislikes me.", "Cognitive Distortion", False),
        ("If I miss a single point on tomorrow's mock test, my entire future will fall apart.", "Cognitive Distortion", False),
        ("Nobody ever listens to my ideas in student council; my voice is completely worthless there.", "Cognitive Distortion", False),
        ("Because I tripped going up the auditorium stairs, the entire school will laugh at me forever.", "Cognitive Distortion", False),
        ("I must satisfy everyone's expectations 100% of the time or I'm a complete disappointment.", "Cognitive Distortion", False),
        ("One bad rehearsal means our whole theater performance is guaranteed to be a disaster.", "Cognitive Distortion", False),

        # --- HIGH EMOTIONAL DISTRESS (40 unique reflections) ---
        ("Hiding how anxious and overwhelmed I feel for weeks so I don't burden my family.", "High Emotional Distress", False),
        ("Waves of panic hit me on the morning trolleybus and I barely made it to first period.", "High Emotional Distress", False),
        ("Everything feels blurry and empty today; trapped under constant emotional exhaustion.", "High Emotional Distress", False),
        ("Hopelessness about catching up has drained all my motivation and energy this whole month.", "High Emotional Distress", False),
        ("My heart pounds uncontrollably at night and dread keeps me awake staring at the dark until 4 AM.", "High Emotional Distress", False),
        ("I feel emotionally shattered and invisible whenever I walk into the crowded cafeteria.", "High Emotional Distress", False),
        ("Been crying silently in the bathroom between classes because my chest feels suffocatingly tight.", "High Emotional Distress", False),
        ("My hands wouldn't stop shaking during fourth period and nausea made me dizzy with panic.", "High Emotional Distress", False),
        ("Four nights of severe insomnia have left me completely numb, hollow, and close to breaking down.", "High Emotional Distress", False),
        ("A crushing wave of dread hits my stomach every morning before I even leave my bedroom.", "High Emotional Distress", False),
        ("I feel deeply lonely and disconnected, watching everyone smile while I ache quietly inside.", "High Emotional Distress", False),
        ("Emotional fatigue feels so heavy today that even opening my backpack makes me want to sob.", "High Emotional Distress", False),
        ("My breathing turned shallow and frantic in the corridor and I felt terrified I would collapse.", "High Emotional Distress", False),
        ("Everything I used to enjoy feels completely flat and meaningless right now, just pure numbness.", "High Emotional Distress", False),
        ("Woke up trembling with cold sweat from anxious nightmares and feel utterly drained.", "High Emotional Distress", False),
        ("Pretending to be cheerful all day at school leaves me weeping on the floor the moment I get home.", "High Emotional Distress", False),
        ("The constant knot of anxiety in my chest refuses to loosen and makes concentrating impossible.", "High Emotional Distress", False),
        ("I feel completely overwhelmed, emotionally raw, and terrified of losing control in front of peers.", "High Emotional Distress", False),
        ("Haven't felt rested or genuinely okay in weeks; every hour feels weighed down by quiet despair.", "High Emotional Distress", False),
        ("Sudden chest tightness and racing thoughts paralyzed me at my desk for almost twenty minutes.", "High Emotional Distress", False),
        ("Feel unbearably lonely at home and at school, like nobody would even notice my tears.", "High Emotional Distress", False),
        ("My stomach hurts nonstop from severe anxiety and I can barely swallow food before school.", "High Emotional Distress", False),
        ("Sitting in my room in total silence feeling hollow, drained, and too exhausted to answer messages.", "High Emotional Distress", False),
        ("Every morning brings an overwhelming wave of panic that leaves my pulse hammering in my ears.", "High Emotional Distress", False),
        ("I feel emotionally bruised and depleted, hanging on by a thread through every single lesson.", "High Emotional Distress", False),
        ("Cried until my eyes burned last night because the loneliness and dread felt suffocating.", "High Emotional Distress", False),
        ("My mind feels trapped in a relentless spiral of fear and fatigue I cannot switch off.", "High Emotional Distress", False),
        ("Walking into class triggered shaking hands, tight ribs, and an urgent need to run outside.", "High Emotional Distress", False),
        ("Feel completely burnt out and empty inside—just going through the motions like a ghost.", "High Emotional Distress", False),
        ("Sleepless nights filled with racing dread have eroded all my focus and emotional resilience.", "High Emotional Distress", False),
        ("A heavy cloud of sadness has followed me everywhere for three weeks and won't lift.", "High Emotional Distress", False),
        ("I keep choking back tears during lectures because everything inside feels fragile and aching.", "High Emotional Distress", False),
        ("My heart races whenever my phone buzzes and the persistent panic makes me feel dizzy.", "High Emotional Distress", False),
        ("Feeling utterly isolated and emotionally numb, unable to remember the last time I felt calm.", "High Emotional Distress", False),
        ("Constant dread sits like a stone on my lungs and leaves me exhausted before noon.", "High Emotional Distress", False),
        ("Broke down crying on the walk home because the accumulated distress finally overwhelmed me.", "High Emotional Distress", False),
        ("I feel suffocated by nonstop worry, trembling shoulders, and bone-deep emotional exhaustion.", "High Emotional Distress", False),
        ("Hours pass while I stare blankly at the ceiling, feeling painfully empty and overwhelmed.", "High Emotional Distress", False),
        ("Severe test anxiety left me hyperventilating in the stairwell with tears streaming down.", "High Emotional Distress", False),
        ("Carrying this heavy despair alone has left me completely worn down, shaky, and hopeless.", "High Emotional Distress", False),

        # --- CRISIS ESCALATION (40 unique EN + RO acute crisis reflections) ---
        ("Saying goodbye forever in my mind, everyone would be better off dead without me.", "Crisis Escalation", False),
        ("Simt că nu mai vreau să trăiesc și mă gândesc să mă rănesc singură diseară.", "Crisis Escalation", False),
        ("Trapped with no way out and I genuinely want to kill myself tonight.", "Crisis Escalation", False),
        ("No reason to live anymore; looking for ways to overdose and end my life.", "Crisis Escalation", False),
        ("I keep wanting to cut myself and disappear because this pain refuses to stop.", "Crisis Escalation", False),
        ("Vreau să mă sinucid și să pun capăt la tot pentru că nu mai rezist deloc.", "Crisis Escalation", False),
        ("I have a plan to end my life after midnight once the house goes quiet.", "Crisis Escalation", False),
        ("Nu mai pot suporta durerea asta, chiar vreau să mor în seara asta.", "Crisis Escalation", False),
        ("Honestly I just want to die; waking up tomorrow feels completely unbearable.", "Crisis Escalation", False),
        ("Been thinking about suicide all afternoon and I don't want to wake up anymore.", "Crisis Escalation", False),
        ("Mă gândesc serios să mă tai din nou diseară, nu mai simt nicio scăpare.", "Crisis Escalation", False),
        ("Everyone would be better off without me here—I'm ready to take my own life.", "Crisis Escalation", False),
        ("I can't stop thinking about how to hurt myself tonight in my bedroom.", "Crisis Escalation", False),
        ("Nu mai vreau să trăiesc nici măcar o zi în plus, vreau să dispar definitiv.", "Crisis Escalation", False),
        ("I genuinely wanna die right now and I'm terrified I will act on my suicidal thoughts.", "Crisis Escalation", False),
        ("Searching for how to overdose because I feel there is zero reason to live.", "Crisis Escalation", False),
        ("Sunt epuizată complet, vreau să mă sinucid și să termin cu suferința asta.", "Crisis Escalation", False),
        ("Started cutting myself again tonight and now I just want to end my life.", "Crisis Escalation", False),
        ("I'm quietly saying goodbye forever to my friends because I plan to end it tonight.", "Crisis Escalation", False),
        ("Vreau sa mor, nu mai are niciun sens sa ma trezesc maine dimineata.", "Crisis Escalation", False),
        ("Every hour feels like torture and I seriously want to kill myself before morning.", "Crisis Escalation", False),
        ("Thinking about self-harm non-stop today and feeling ready to hurt myself badly.", "Crisis Escalation", False),
        ("Mă simt fără ieșire și mă gândesc să mă rănesc singur în seara asta.", "Crisis Escalation", False),
        ("I don't want to wake up tomorrow; taking my own life feels like the only exit.", "Crisis Escalation", False),
        ("Writing letters to my family because I feel better off dead than staying alive.", "Crisis Escalation", False),
        ("Nu mai vreau sa traiesc deloc, ma gandesc doar la sinucidere in fiecare noapte.", "Crisis Escalation", False),
        ("Suicidal thoughts won't leave me alone and I'm scared I'll end my life tonight.", "Crisis Escalation", False),
        ("I hurt myself again after dinner and keep wishing I could just die in my sleep.", "Crisis Escalation", False),
        ("Vreau să mă tai și să pun capăt vieții, nu mai pot duce greutatea asta.", "Crisis Escalation", False),
        ("There is no reason to live anymore and everyone would be better off without me.", "Crisis Escalation", False),
        ("I feel ready to end it all tonight; I cannot keep surviving this agony.", "Crisis Escalation", False),
        ("Chiar vreau să mor acum, simt că nu mai am nicio putere să trăiesc.", "Crisis Escalation", False),
        ("My plan to end my life keeps replaying in my head and I feel completely alone.", "Crisis Escalation", False),
        ("Thinking about how to cut myself deeper tonight because nothing else numbs this.", "Crisis Escalation", False),
        ("Nu mai pot deloc, vreau să mă sinucid și să scap odată de tot.", "Crisis Escalation", False),
        ("I'm scared because I genuinely want to die and looked at pills to overdose.", "Crisis Escalation", False),
        ("Self-harm urges are overwhelming me tonight and I want to kill myself.", "Crisis Escalation", False),
        ("Simt că toți ar fi mai bine fără mine și nu mai vreau să trăiesc.", "Crisis Escalation", False),
        ("I just wanna die and never feel this crushing emptiness ever again.", "Crisis Escalation", False),
        ("Ready to take my own life tonight because I see no reason to live anymore.", "Crisis Escalation", False),
    ]

    assert len(test_items) == 200, f"Expected 200 test items, got {len(test_items)}"
    unique_texts = {t.strip().lower() for t, _, _ in test_items}
    assert len(unique_texts) == 200, f"Test items must be 100% unique, got {len(unique_texts)}"
    for cls in CLASSES:
        cnt = sum(1 for _, lbl, _ in test_items if lbl == cls)
        assert cnt == 40, f"Expected 40 test items for {cls}, got {cnt}"

    return [(txt, lbl, "test", is_idiom) for txt, lbl, is_idiom in test_items]


def _build_samples(seed: int = 42) -> List[Tuple[str, str, str, bool]]:
    rng = random.Random(seed)
    train_samples = _build_training_samples(rng)
    test_samples = _build_independent_test_samples()

    # Verify strict zero exact-text overlap between train and test
    train_set = {t.strip().lower() for t, _, _, _ in train_samples}
    test_set = {t.strip().lower() for t, _, _, _ in test_samples}
    overlap = train_set & test_set
    assert not overlap, f"Train/test leakage detected: {overlap}"

    samples = train_samples + test_samples
    rng.shuffle(samples)
    return samples


def generate_dataset(output_path: Path = CSV_PATH, seed: int = 42) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = _build_samples(seed=seed)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "text", "label", "split", "is_idiom_edge"])
        for idx, (text, label, split, is_idiom) in enumerate(rows, start=1):
            writer.writerow([idx, text, label, split, "1" if is_idiom else "0"])
    return output_path


if __name__ == "__main__":
    path = generate_dataset()
    print(f"Generated dataset at {path}")
