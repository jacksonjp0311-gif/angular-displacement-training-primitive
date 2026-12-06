"""Fixed, documented probe set used by every measurement in this repo.

32 short English sentences, hand-written for this repo (no dataset download).
They are tokenised with the GPT-2 tokenizer; no BOS token is prepended.
Changing this list changes every number in data/; do not edit without
re-running scripts/run_all.sh and recording the change in data/RUNINFO.json.
"""

PROBES = [
    "The capital of France is Paris, and the capital of Italy is Rome.",
    "She opened the door, looked outside, and saw that it was raining.",
    "Two plus three equals five, and five plus five equals ten.",
    "The quick brown fox jumps over the lazy dog near the river.",
    "In 1969, astronauts landed on the Moon for the first time.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "He forgot his umbrella, so he got wet on the way home.",
    "The cat sat on the mat while the dog slept by the fire.",
    "Photosynthesis converts sunlight, water and carbon dioxide into sugar.",
    "The meeting was moved from Monday to Wednesday afternoon.",
    "A triangle has three sides and its angles add up to 180 degrees.",
    "My favourite season is autumn because the leaves change colour.",
    "The train to Boston leaves at seven and arrives at ten.",
    "If it rains tomorrow, the picnic will be held indoors.",
    "Shakespeare wrote Hamlet, Macbeth and many other plays.",
    "The stock market fell sharply after the announcement.",
    "Please remember to buy milk, eggs and bread on your way back.",
    "The function returns the sum of all even numbers in the list.",
    "Mount Everest is the highest mountain above sea level on Earth.",
    "The children laughed as the clown juggled five red balls.",
    "Light travels faster than sound, which is why we see lightning first.",
    "The recipe calls for two cups of flour and one egg.",
    "After the storm, the village spent weeks repairing the bridge.",
    "Electrons carry a negative charge and protons a positive one.",
    "The library closes at nine on weekdays and at five on Sundays.",
    "She learned to play the piano when she was six years old.",
    "The river flows north for two hundred miles before reaching the sea.",
    "A good night's sleep improves memory and concentration.",
    "The committee voted to approve the new budget by a narrow margin.",
    "Bees collect nectar from flowers and turn it into honey.",
    "The old lighthouse has guided ships along this coast for a century.",
    "When the bell rang, the students packed their bags and left.",
]

# Toy fine-tuning task (Experiment B delta): 48 invented word-pair facts.
# The model is trained to complete "The code word for X is" -> " Y".
TOY_PAIRS = [
    ("apple", "zebra"), ("river", "candle"), ("window", "tiger"), ("pencil", "ocean"),
    ("garden", "rocket"), ("mirror", "violin"), ("basket", "planet"), ("castle", "pepper"),
    ("forest", "button"), ("bottle", "eagle"), ("ladder", "cotton"), ("silver", "monkey"),
    ("hammer", "tulip"), ("island", "copper"), ("jacket", "falcon"), ("kitten", "marble"),
    ("lemon", "anchor"), ("meadow", "wagon"), ("needle", "thunder"), ("orange", "saddle"),
    ("pillow", "dragon"), ("rabbit", "glacier"), ("saddle", "lantern"), ("tunnel", "parrot"),
    ("valley", "helmet"), ("wallet", "comet"), ("yellow", "barrel"), ("anchor", "meadow"),
    ("bridge", "walnut"), ("carpet", "falcon"), ("desert", "trumpet"), ("engine", "orchid"),
    ("feather", "cannon"), ("guitar", "pebble"), ("harbor", "lizard"), ("insect", "velvet"),
    ("jungle", "teapot"), ("kettle", "badger"), ("lizard", "summit"), ("magnet", "willow"),
    ("napkin", "beacon"), ("oyster", "shovel"), ("puzzle", "harbor"), ("quartz", "rattle"),
    ("rocket", "spinach"), ("spider", "goblet"), ("timber", "pirate"), ("velvet", "mustard"),
]
