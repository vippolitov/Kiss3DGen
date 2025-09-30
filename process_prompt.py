import torch 
import random 
import yaml
import json
import numpy as np

from tqdm import tqdm

from pipeline.utils import logger, TMP_DIR, OUT_DIR
from models.llm.llm import load_llm_model, get_llm_response

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def create_llm(config_path):

    with open(config_path, 'r') as config_file:
        config_ = yaml.load(config_file, yaml.FullLoader)
    # load llm
    llm_configs = config_.get('llm', None)
    if llm_configs is not None:
        logger.info('==> Loading LLM ...')
        llm_device = llm_configs.get('device', 'cpu')
        llm, llm_tokenizer = load_llm_model(llm_configs['base_model'])
        llm.to(llm_device)
        logger.warning(f"GPU memory allocated after load llm model on {llm_device}: {torch.cuda.memory_allocated(device=llm_device) / 1024**3} GB")
    else:
        llm, llm_tokenizer = None, None
    return llm, llm_tokenizer

def get_detailed_prompt(llm_model, llm_tokenizer, prompt, seed=None):
    if llm_model is not None:
        detailed_prompt = get_llm_response(llm_model, llm_tokenizer, prompt, seed=seed)

        logger.info(f"LLM refined prompt result: \"{detailed_prompt}\"")
        return detailed_prompt
    return prompt

if __name__ == "__main__":
    device = "cuda:0"
    seed = 121
    seed_everything(seed)
    llm_model, llm_tokenizer = create_llm(config_path='./pipeline/pipeline_config/default.yaml')
    # prompts = [
    #     "ant animal", "crab animal", "beetle animal", "lobster animal", "ant colony", "crab warrior", "insect creature",
    #     "bicycle", "motorcycle", "tandem bike", "electric scooter", "mountain bicycle", "racing motorcycle", "vintage bike",
    #     "bird animal", "dinosaur animal", "eagle animal", "raptor dinosaur", "prehistoric creature", "feathered dinosaur", "flightless bird",
    #     "car", "carriage", "sports car", "horse carriage", "vintage car", "electric car", "royal carriage",
    #     "dwarf", "minotaur", "elf warrior", "orc brute", "stone dwarf", "labyrinth minotaur", "fantasy hero",
    #     "gopher animal", "kangaroo animal", "prairie dog", "wallaby animal", "burrowing rodent", "jumping marsupial", "outback wildlife",
    #     "horse animal", "horse skeleton", "war horse", "zombie horse", "wild stallion", "skeleton rider", "equestrian statue",
    #     "animal", "lego animal", "toy animal", "blocky creature", "pixel animal", "plush animal", "cartoon animal",
    #     "magnolia tree", "sakura tree", "cherry blossom", "flowering tree", "magnolia blossom", "spring orchard", "petal shower",
    #     "space marine", "ww2 soldier", "futuristic soldier", "battle armor marine", "trench soldier", "galactic trooper", "historic infantry",
    #     "mermaid", "seahorse", "underwater princess", "ocean creature", "aquatic fairy", "coral reef scene", "mythic sea being",
    #     "man standing", "robot standing", "woman standing", "android standing", "silhouette standing", "cyborg figure", "person posing",
    #     "atakebune ship", "modern yacht", "samurai warship", "luxury yacht", "wooden galleon", "harbor marina", "sailing catamaran",
    #     "gothic cathedral", "hindu temple", "baroque cathedral", "buddhist temple", "stone sanctuary", "ancient shrine", "spiritual monument",
    #     "chair", "gothic throne, royal", "rocking chair", "wooden throne", "ornate seat", "velvet armchair", "royal dais",
    #     # new rows
    #     "dragon", "phoenix", "wyvern", "firebird", "mythic serpent", "storm dragon", "reborn bird",
    #     "desert", "oasis", "sand dunes", "camel caravan", "mirage", "ancient ruins", "palms by water",
    #     "volcano", "glacier", "lava eruption", "iceberg", "frozen volcano", "crystal cave", "molten core",
    #     "pirate", "ninja", "corsair", "samurai", "masked assassin", "treasure hunter", "shadow fighter",
    #     "robot dog", "cyber cat", "android wolf", "mechanical fox", "AI pet", "metal creature", "digital beast",
    #     "wizard", "witch", "sorcerer", "enchantress", "dark mage", "spellcaster", "arcane scholar",
    #     "forest", "city", "enchanted woods", "futuristic skyline", "urban jungle", "abandoned ruins", "neon streets",
    #     "spaceship", "submarine", "starfighter", "deep-sea vessel", "alien cruiser", "steampunk airship", "exploration pod",
    #     "giant", "titan", "colossus", "stone golem", "mountain giant", "sky behemoth", "ancient guardian",
    #     "sun", "moon", "solar flare", "crescent moon", "lunar eclipse", "rising dawn", "cosmic sphere",
    #     # 10 more
    #     "castle", "fortress", "royal palace", "stone citadel", "haunted castle", "desert stronghold", "floating fortress",
    #     "lion", "tiger", "panther", "saber-tooth cat", "jungle predator", "mythic chimera", "golden lion",
    #     "river", "waterfall", "flowing stream", "mountain spring", "jungle river", "crystal falls", "underground river",
    #     "knight", "samurai warrior", "armored knight", "dark templar", "holy crusader", "ronin warrior", "paladin",
    #     "robot", "alien", "cyborg overlord", "extraterrestrial invader", "android worker", "bio-mechanical hybrid", "synthetic drone",
    #     "train", "airplane", "bullet train", "vintage steam engine", "cargo plane", "hot air balloon", "zeppelin",
    #     "apple", "orange", "giant apple", "sliced orange", "fruit basket", "candied fruit", "alien fruit",
    #     "mountain", "canyon", "snowy peak", "desert canyon", "volcanic ridge", "misty mountain", "stone cliffs",
    #     "warrior", "monk", "battle fighter", "shaolin monk", "arena gladiator", "peaceful hermit", "street brawler",
    #     "book", "scroll", "ancient tome", "digital ebook", "magical grimoire", "lost manuscript", "library codex",
    # ]
    prompts = []
    prompts += [
    # 35 new rows × 7 prompts = 245 new prompts

        "penguin", "polar bear", "arctic fox", "walrus", "seal pup", "snowy owl", "ice floe scene",
        "cactus", "baobab tree", "succulent plant", "desert bloom", "ancient baobab", "spiny cactus", "arid oasis",
        "astronaut", "alien explorer", "space traveler", "cosmic wanderer", "orbital technician", "starfarer", "lunar settler",
        "samurai", "viking", "ronin", "berserker", "shield maiden", "battle chieftain", "ancient raider",
        "robot chef", "cyborg farmer", "android waiter", "kitchen automaton", "AI barista", "harvest droid", "mech worker",
        "jungle", "savanna", "rainforest canopy", "golden grasslands", "tropical swamp", "dense vines", "wild clearing",
        "ocean wave", "coral reef", "giant swell", "sea cave", "sunset beach", "kelp forest", "storm surge",
        "butterfly", "dragonfly", "colorful moth", "glasswing butterfly", "neon insect", "firefly swarm", "fluttering wings",
        "castle tower", "pyramid", "wizard’s tower", "glass skyscraper", "ancient ziggurat", "desert pyramid", "spiral spire",
        "robot child", "hologram teacher", "digital student", "AI nanny", "augmented kid", "cybernetic toddler", "synthetic pupil",
        "gladiator", "centurion", "arena fighter", "roman legionary", "slave warrior", "sand battlefield", "steel challenger",
        "wolf", "bear", "dire wolf", "grizzly", "lone predator", "pack hunter", "mythic beast",
        "windmill", "lighthouse", "old mill", "beacon tower", "harbor light", "coastal windmill", "rustic tower",
        "ballerina", "boxer", "dancer", "martial artist", "opera singer", "circus acrobat", "stage performer",
        "doctor", "firefighter", "nurse", "paramedic", "surgeon", "rescue worker", "lifeguard",
        "volcano god", "sea goddess", "forest spirit", "sky deity", "mountain titan", "river guardian", "storm elemental",
        "meteor", "comet", "asteroid", "shooting star", "space debris", "impact crater", "cosmic fireball",
        "robot snake", "mechanical bird", "cyber shark", "metallic insect", "AI jellyfish", "synthetic lizard", "android fish",
        "train station", "airport", "bus depot", "spaceport", "harbor docks", "airship bay", "railway yard",
        "apple pie", "sushi", "spaghetti", "ramen bowl", "fusion dish", "ancient feast", "future food",
        "tornado", "hurricane", "cyclone", "dust storm", "whirlwind", "storm front", "tempest",
        "fairy", "goblin", "nymph", "troll", "sprite", "forest imp", "dark fae",
        "market", "bazaar", "futuristic mall", "street vendor", "night market", "trading post", "souvenir shop",
        "spacesuit", "armor", "hazmat suit", "nano suit", "deep-sea suit", "exoskeleton", "ceremonial armor",
        "owl", "hawk", "falcon", "night predator", "hunting bird", "desert falcon", "mystic owl",
        "lava lamp", "neon sign", "holographic display", "glowing crystal", "light orb", "color swirl", "energy sphere",
        "camel", "elephant", "yak", "bison", "oxen herd", "pack animal", "jungle elephant",
        "sunflower", "rose", "orchid", "lotus", "wildflower field", "giant bloom", "alien flower",
        "mask", "helmet", "tribal mask", "ceremonial helm", "gas mask", "virtual visor", "mythic mask",
        "treehouse", "igloo", "hut", "tent", "underground bunker", "floating house", "ice cabin",
        "wizard staff", "magic wand", "scepter", "enchanted relic", "orb of power", "witch’s broom", "ancient rod",
        "time machine", "portal", "wormhole", "hourglass relic", "quantum gate", "temporal rift", "dimension door",
        "robot insect", "drone swarm", "nanobot cloud", "mechanical wasp", "AI hive", "tiny automaton", "tech beetle",
        "river boat", "canoe", "kayak", "steam paddleboat", "dragon boat", "raft", "fishing vessel",
        "angel", "demon", "cherub", "fallen angel", "celestial warrior", "infernal beast", "heavenly messenger",
        "painting", "sculpture", "graffiti", "digital art", "stone carving", "ancient mural", "futuristic hologram",
    ]
    # prompts += [
    # # 35 new rows × 7 prompts = 245 more prompts
    #     "geisha", "cowboy", "samurai geisha", "wild west outlaw", "kabuki actor", "gunslinger", "frontier rider",
    #     "parrot", "peacock", "colorful macaw", "albino peacock", "jungle bird", "royal feathers", "avian jewel",
    #     "harp", "drum", "grand piano", "electric guitar", "ancient flute", "digital synthesizer", "tribal drum",
    #     "chef", "blacksmith", "pastry baker", "sword forger", "street food cook", "artisan craftsman", "grill master",
    #     "zebra", "giraffe", "striped horse", "long-necked beast", "savanna grazer", "wild safari", "exotic mammal",
    #     "surfboard", "skis", "snowboard", "windsurf sail", "ocean surf", "alpine slope", "extreme sports gear",
    #     "bonsai", "ivy", "mini tree", "hanging vine", "bonsai forest", "living wall", "creeping plant",
    #     "robot medic", "AI soldier", "drone doctor", "combat android", "healing droid", "rescue bot", "tech guardian",
    #     "mercury", "venus", "mars colony", "jupiter storm", "saturn rings", "uranus ice giant", "neptune winds",
    #     "archer", "gunslinger", "bow hunter", "crossbowman", "sniper", "laser marksman", "ancient huntsman",
    #     "sandcastle", "igloo fortress", "ice palace", "desert tower", "snow fort", "drifting castle", "beach citadel",
    #     "phoenix egg", "dragon egg", "crystal egg", "alien cocoon", "mythic hatchling", "serpent egg", "glowing orb",
    #     "cyberpunk hacker", "steampunk inventor", "retro pilot", "future mercenary", "digital outlaw", "clockwork engineer", "time traveler",
    #     "jellyfish", "octopus", "squid swarm", "cuttlefish", "deep sea monster", "luminescent jelly", "abyssal tentacle",
    #     "astral body", "spirit", "ethereal ghost", "soul wisp", "phantom figure", "astral projection", "dream shade",
    #     "museum", "gallery", "art exhibit", "history archive", "science hall", "futuristic pavilion", "ancient collection",
    #     "miner", "astronaut miner", "coal digger", "lunar prospector", "gold rush worker", "asteroid miner", "crystal digger",
    #     "dune buggy", "hover car", "mars rover", "hoverboard", "sand crawler", "retro hovercar", "future taxi",
    #     "rainbow", "aurora", "storm rainbow", "northern lights", "cosmic arc", "fire rainbow", "dream lights",
    #     "spider", "scorpion", "tarantula", "arachnid queen", "desert scorpion", "web spinner", "giant arachnid",
    #     "witch hut", "haunted house", "spooky mansion", "abandoned shack", "cursed cabin", "forest hut", "ruined manor",
    #     "puppet", "doll", "marionette", "voodoo doll", "ball jointed doll", "creepy puppet", "string toy",
    #     "tank", "battleship", "fighter jet", "missile truck", "armored mech", "submarine hunter", "combat drone",
    #     "ice cream", "cake", "cupcake", "gelato bowl", "frozen dessert", "birthday pastry", "gourmet sweet",
    #     "kangaroo robot", "cyber horse", "mechanical elephant", "dino mech", "android gorilla", "metal falcon", "iron turtle",
    #     "sculptor", "painter", "stone carver", "digital artist", "street painter", "sand sculptor", "glass blower",
    #     "rain", "snow", "hailstorm", "fog", "sun shower", "ice rain", "drizzle",
    #     "superhero", "villain", "masked vigilante", "mutant hero", "alien villain", "street avenger", "cosmic nemesis",
    #     "castle ruins", "roman aqueduct", "medieval abbey", "stone colosseum", "ancient amphitheater", "broken tower", "desert temple",
    #     "compass", "map", "old globe", "starmap", "navigation device", "ancient chart", "digital GPS",
    #     "phoenix rider", "dragon knight", "griffin tamer", "wyvern master", "sky rider", "chimera hunter", "pegasus rider",
    #     "glacier cave", "sand dune", "underwater cave", "crystal cavern", "lava tunnel", "ice cavern", "mystic grotto",
    #     "detective", "spy", "private investigator", "undercover agent", "hacker detective", "noir sleuth", "future spy",
    #     "fountain", "statue", "garden fountain", "angel statue", "digital fountain", "lion statue", "ancient sculpture",
    #     "tribal warrior", "nomad", "desert wanderer", "mountain hermit", "island native", "plains hunter", "sea voyager",
    # ]

    
    prompts += [
        # 35 new rows × 7 prompts = 245 prompts (only tangible 3D objects)
        "quantum computer", "supercomputer", "server rack", "quantum chip", "cooling chamber", "fiber cable box", "datacenter unit",
        "binary block sculpture", "QR cube", "barcode panel", "number tile set", "LED number wall", "cipher lock", "data crystal",
        "circuit board", "microchip", "transistor array", "silicon wafer", "nano circuit", "logic gate sculpture", "processor core",
        "traffic light", "stop sign", "road barrier", "GPS device", "highway toll gate", "city lamp post", "smart traffic sensor",
        "microscope", "telescope", "electron microscope", "radio telescope dish", "spectrometer unit", "binoculars", "satellite sensor",
        "laboratory flask", "test tube", "beaker", "pipette", "centrifuge", "micropipette", "chemical mixer machine",
        "3D printer", "laser cutter", "CNC machine", "industrial robot arm", "factory conveyor", "soldering station", "assembly line module",
        "gear", "pulley", "lever", "screw mechanism", "spring coil", "gearbox", "hydraulic press",
        "chessboard", "dice", "playing cards", "roulette wheel", "mahjong set", "domino tiles", "puzzle cube",
        "hieroglyph tablet", "cuneiform tablet", "runestone", "calligraphy plaque", "graffiti wall piece", "digital glyph cube", "emoji sculpture",
        "flag", "banner", "national emblem statue", "tribal totem", "pirate flag pole", "peace dove statue", "digital logo cube",
        "painting brush", "ink pen", "spray paint can", "stylus pen", "engraving tool", "charcoal stick", "digital stylus",
        "stadium", "arena", "theater stage model", "concert hall", "colosseum miniature", "lecture podium", "expo pavilion",
        "robot vacuum", "smartphone", "tablet", "laptop", "smartwatch", "earbuds", "AR headset",
        "DNA helix model", "protein ball structure", "chromosome model", "molecular bond sculpture", "RNA spiral", "genetic cube puzzle", "nucleotide kit",
        "solar panel", "wind turbine", "hydro dam", "geothermal drill unit", "fusion reactor core", "battery pack", "tidal generator",
        "rocket launch pad", "control console", "satellite dish", "mission patch plaque", "ground antenna tower", "space capsule", "launch tower",
        "drone", "quadrotor", "fixed wing UAV", "delivery drone", "combat drone", "nano drone", "survey drone",
        "subway car", "tram", "metro station model", "ticket gate machine", "railcar", "elevated train", "bullet subway",
        "bridge", "tunnel", "suspension bridge", "stone arch", "steel viaduct", "drawbridge", "glass walkway",
        "cryptocurrency coin", "blockchain cube sculpture", "digital wallet hardware", "NFT collectible figure", "crypto mining rig", "token chip", "block cube",
        "shopping cart", "cash register", "credit card terminal", "ATM machine", "digital kiosk", "point of sale scanner", "self-checkout station",
        "calendar block", "clock", "hourglass", "sundial", "atomic clock unit", "digital timer device", "cosmic globe",
        "school desk", "chalkboard", "whiteboard", "projector machine", "exam paper stack", "graduation cap", "lecture podium",
        "keyboard", "mouse", "joystick", "game controller", "VR gloves", "haptic vest", "arcade cabinet",
        "skyscraper", "office tower", "apartment block", "glass dome building", "eco building", "vertical farm tower", "futuristic habitat",
        "factory", "warehouse", "power plant", "refinery", "data center", "server farm rack", "industrial dome",
        "satellite image print", "digital map tablet", "heatmap display board", "topographic globe", "weather radar dish", "climate console", "GIS globe",
        "wheelchair", "prosthetic leg", "bionic arm", "hearing aid device", "exosuit", "mobility scooter", "braille reader device",
        "museum artifact", "ancient coin", "pottery shard", "scroll fragment", "sarcophagus", "fossil", "stone tablet",
        "newspaper stack", "magazine", "comic book", "digital e-reader", "press release poster", "billboard ad", "poster wall",
        "cloud sculpture", "server rack", "data drive", "storage tower", "firewall hardware", "API router", "virtual headset cube",
        "flowchart sculpture", "process machine", "decision cube", "neural net model", "pipeline station", "logic diagram board", "state wheel",
        "medal", "trophy", "certificate plaque", "laurel crown", "achievement badge", "digital award cube", "prize ribbon",
        "camera", "tripod", "film reel", "lens kit", "photo album", "video drone", "action cam",
    ]
    prompt_dict = {}
    for prompt in tqdm(prompts, desc="Processing prompts..."): 
        detalied_prompt = get_detailed_prompt(llm_model, llm_tokenizer, "realistic " + prompt)
        print(f"prompt = {prompt}, \n, detalied_prompt = {detalied_prompt}")
        prompt_dict[prompt] = detalied_prompt

    with open(f"another_590_realistic_prompts_seed_{seed}.json", "w", encoding="utf-8") as f:
        json.dump(prompt_dict, f, ensure_ascii=False, indent=4)

        
