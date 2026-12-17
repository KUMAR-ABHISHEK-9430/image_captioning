"""COCO-80 object vocabulary with synonyms, for CHAIR-style object matching (simplified from Rohrbach et al. 2018)."""

SYNONYMS = {
    "person": "person people man men woman women boy boys girl girls child children kid kids guy guys lady ladies "
              "player players baby babies adult adults skier skiers surfer surfers skateboarder snowboarder rider "
              "batter catcher pitcher teenager toddler mother father chef officer cop worker",
    "bicycle": "bicycle bicycles bike bikes cycle", "car": "car cars", "motorcycle": "motorcycle motorcycles motorbike",
    "airplane": "airplane airplanes plane planes jet jets aircraft airliner", "bus": "bus buses",
    "train": "train trains locomotive", "truck": "truck trucks", "boat": "boat boats ship ships kayak canoe sailboat",
    "traffic light": "traffic_light stoplight", "fire hydrant": "fire_hydrant hydrant", "stop sign": "stop_sign",
    "parking meter": "parking_meter meter", "bench": "bench benches", "bird": "bird birds seagull pigeon duck ducks",
    "cat": "cat cats kitten kitty", "dog": "dog dogs puppy", "horse": "horse horses pony", "sheep": "sheep lamb",
    "cow": "cow cows cattle bull", "elephant": "elephant elephants", "bear": "bear bears", "zebra": "zebra zebras",
    "giraffe": "giraffe giraffes", "backpack": "backpack backpacks", "umbrella": "umbrella umbrellas",
    "handbag": "handbag handbags purse", "tie": "tie ties necktie", "suitcase": "suitcase suitcases luggage",
    "frisbee": "frisbee frisbees", "skis": "skis ski", "snowboard": "snowboard snowboards",
    "sports ball": "ball balls soccer_ball football", "kite": "kite kites", "baseball bat": "baseball_bat bat",
    "baseball glove": "baseball_glove glove mitt", "skateboard": "skateboard skateboards",
    "surfboard": "surfboard surfboards", "tennis racket": "tennis_racket racket racquet",
    "bottle": "bottle bottles", "wine glass": "wine_glass", "cup": "cup cups mug mugs",
    "fork": "fork forks", "knife": "knife knives", "spoon": "spoon spoons", "bowl": "bowl bowls",
    "banana": "banana bananas", "apple": "apple apples", "sandwich": "sandwich sandwiches",
    "orange": "orange oranges", "broccoli": "broccoli", "carrot": "carrot carrots", "hot dog": "hot_dog hotdog",
    "pizza": "pizza pizzas", "donut": "donut donuts doughnut doughnuts", "cake": "cake cakes cupcake",
    "chair": "chair chairs", "couch": "couch couches sofa sofas", "potted plant": "potted_plant houseplant",
    "bed": "bed beds", "dining table": "table tables dining_table desk", "toilet": "toilet toilets",
    "tv": "tv tvs television", "laptop": "laptop laptops", "mouse": "mouse", "remote": "remote remotes controller",
    "keyboard": "keyboard keyboards", "cell phone": "cell_phone phone phones cellphone smartphone",
    "microwave": "microwave", "oven": "oven ovens stove", "toaster": "toaster", "sink": "sink sinks",
    "refrigerator": "refrigerator fridge", "book": "book books", "clock": "clock clocks", "vase": "vase vases",
    "scissors": "scissors", "teddy bear": "teddy_bear teddy", "hair drier": "hair_drier hairdryer",
    "toothbrush": "toothbrush toothbrushes",
}
WORD2CLASS = {w: c for c, ws in SYNONYMS.items() for w in ws.split()}
BIGRAMS = {w.replace("_", " ") for w in WORD2CLASS if "_" in w}


def mentioned_objects(words):
    """Word list -> set of COCO classes mentioned (bigrams first, e.g. 'hot dog' is not 'dog')."""
    out, i = set(), 0
    while i < len(words):
        bg = " ".join(words[i : i + 2])
        if bg in BIGRAMS:
            out.add(WORD2CLASS[bg.replace(" ", "_")])
            i += 2
            continue
        if words[i] in WORD2CLASS and "_" not in words[i]:
            out.add(WORD2CLASS[words[i]])
        i += 1
    return out
