"""Which of our 50 part types a product title or a typed search is about: word rules, no ML.

Used by scripts/19_get_real_data.py to turn REAL public data into our test data:
  - Amazon product listings (Amazon Reviews 2023)  -> the real shop catalogue (category column)
  - Amazon customer searches (Shopping Queries)     -> what each real search asks for
A rule = words that must appear, minus words that must NOT appear (tools, bulbs, covers,
home items ...). A text gets a type only when exactly ONE rule fires; otherwise None
(not one of our parts, or unclear). The rules were written by us and checked by eye on
random samples (the counts are in docs/REAL_DATA.md); they are the weakest link of the
real-data tests, so every output keeps the original text for checking.
"""
import re

# Never one of our 50 car parts, whatever else the text says.
NOT_A_CAR_PART = (
    r"\btoys?\b|\blego\b|hot ?wheels|diecast|die-cast|model kit|scale model|\b1:\d{2}\b|key ?chain|sticker|decal|"
    r"emblem|poster|t-?shirt|hoodie|costume|\bmugs?\b|ornament|necklace|jewelry|pendant|\bpatch\b|\bcake\b|"
    r"\bbooks?\b|\b(repair|service|owner'?s|shop) manuals?\b|\bdvd\b|puzzle|\brc\b|r/c|remote control|\bdrones?\b|bicycle|\bbikes?\b|\bmtb\b|"
    r"scooter|skateboard|wheelchair|stroller|golf cart|lawn ?mower|\bmowers?\b|chain ?saw|trimmer|weed ?eater|"
    r"blower|generator|pressure washer|outboard|\bboats?\b|marine|jet ?ski|kayak|\batv\b|\butv\b|dirt ?bike|"
    r"pit ?bike|go ?-?karts?|mini ?bike|moped|motorcycle|harley|snowmobile|tractor|forklift|aquarium|fish tank|"
    r"\bponds?\b|fountain|garden|\brv\b|camper|\btrailers?\b|\bhome\b|\bhouse\b|\bnest\b|"
    r"ecobee|honeywell|\bwall\b|vanity|makeup|shower|kitchen|\btools?\b|wrench|\bsockets?\b|puller|remover|"
    r"removal|installer|tester|\bgauges?\b|gapper|pliers|\bscanner\b|multimeter|cleaner|cleaning|polish|"
    r"restorer|restoration|\bwax\b|\bpaint\b|primer|touch ?up|\btape\b|adhesive|\bglue\b|epoxy|sealant|"
    r"stop leak|additive|lubricant|grease|anti-?seize|\bvinyl\b|\bwrap\b|\bfilm\b|\btint\b|(?<!dodge )\bchargers?\b|"
    r"maintainer|jump ?starter|jump ?box|\bmanikin\b|mannequin|\bdog\b|\bcat\b|\bpet\b|\bbaby\b|"
    r"\bbluetooth adapter\b|fm transmitter|replica|airsoft|suppressor|solvent trap|\bkids?\b|ride-?on|"
    r"\bjackets?\b|\bmen'?s\b|\bwomen'?s\b|\bhats?\b|vacuum cleaner|cordless vacuum|\bdyson\b|roomba|"
    r"sunglasses|goggles|\boakley\b|loupes?|dental|evinrude|briggs|stratton|tecumseh|kohler|husqvarna|stihl|"
    r"poulan|ryobi|\btoro\b|cub cadet|harbor freight|refrigerator|fridge|\bpc\b|computer|\bcpu\b|subwoofer|"
    r"earbuds?|headphones?|"
    r"club ?car\b|\bez-?go\b|e-z-go|john deere|\bdeere\b|kubota|yanmar|\bpolaris\b|\byamaha\b|\bkawasaki\b|"
    r"\bcan-?am\b|\btrx ?\d{3}|sportrax|\bfarm\b|slip clutch|\bbobcat\b|skid steer|sea-?doo|\bonan\b|mercruiser|"
    r"\blift trucks?\b|\bdometic\b|\bstens\b|shindaiwa|\bhonda atc\b|\batc ?\d{2,3}|\bchild\b|\bchildren\b|"
    r"\bride on (car|toy|truck|jeep)s?\b|power wheels|s&s cycle|\becho (oem|pb|srm|cs)\b|\bair brake\b|"
    r"\bdial indicators?\b"
)

# Phrases removed before the rules run: they name things that are NOT in the box or not wanted.
NOT_INCLUDED = re.compile(
    r"\b(lug nuts?|center caps?|bulbs?|tires?|hardware|motor|harness)( are| is)? not included\b|"
    r"\b(without|w/o|no) (the )?(bulbs?|motor|ballast|ballest|pads|thermostat|doors?)\b|"
    r"\b(with|w/|w) (wiring )?harness\b|\bplug (and|&|n) play\b|\bbulbs? (not )?included\b")

# Car words, for parts whose name is also a home or garden item (thermostat, water pump ...).
CAR_CONTEXT = (
    r"\b(19[5-9]\d|20[0-3]\d)\b|\b\d{2}-\d{2}\b|\bengine\b|\bvehicles?\b|\bcars?\b|\btrucks?\b|\bsuv\b|"
    r"\bauto\b|automotive|\boem\b|\bv6\b|\bv8\b|\b\d\.\d ?l\b|\bcyl\b|cylinder|coolant|\bmotor\b|"
    r"toyota|honda|\bford\b|chevy|chevrolet|nissan|hyundai|\bkia\b|mazda|subaru|\bbmw\b|mercedes|\baudi\b|"
    r"\bvw\b|volkswagen|\bjeep\b|dodge|\bram\b|\bgmc\b|lexus|acura|infiniti|mitsubishi|buick|cadillac|"
    r"chrysler|lincoln|volvo|\bmini\b|porsche|\bsaab\b|suzuki|isuzu|pontiac|saturn|mercury|scion|\bfiat\b|"
    r"silverado|tacoma|camry|corolla|civic|accord|f-?150|f-?250|wrangler|tahoe|explorer|mustang|altima|"
    r"sienna|odyssey|cr-?v|rav-?4|prius|jetta|passat|golf|sentra|maxima|pathfinder|sierra|ranger|escape"
)

# type: (must match, must not match). Patterns are searched in the lower-case text.
RULES = {
    "AIR COMPRESSOR": (r"\b(a/?c|ac|air ?con(ditioning|ditioner)?)\b.{0,12}\bcompressors?\b",
                       r"\bcompressor clutch\b|\bclutch (assembly|coil|kit|only|repair|hub|bearing|plate)\b|\bswitch\b|\bvalve\b|"
                       r"\bseal\b|\bhose\b|tire|inflator|\bbypass pulleys?\b|\bbrackets?\b"),
    "ALTERNATOR": (r"\balternators?\b",
                   r"\bpulley\b|\bbelt\b|regulator|brush|rectifier|decoupler|\bconnector\b|\bplug\b|\bwires?\b|"
                   r"harness|\bbearing\b|\bfan\b|\bbracket\b|\bdiode\b|\brepair kit\b"),
    "BATTERY": (r"\bbatter(y|ies)\b",
                r"\baa\b|\baaa\b|\b9v\b|\bcoin\b|cr2032|key ?fob|remote|phone|laptop|watch|\bcables?\b|terminal|"
                r"\bbox\b|monitor|disconnect|\btray\b|hold ?down|\bblanket\b|\bwarmer\b|\bisolator\b|"
                r"powered|operated|\bsolar\b|\bpack\b|\bbank\b|\blithium ion\b|\bfor (kids|toy)|\bfios\b|\bsla\b|"
                r"\bups\b|\b\d(\.\d)? ?ah\b|\bclamps?\b|\blifepo4\b"),
    "BRAKE CALIPER": (r"\bcalipers?\b",
                      r"\bpads?\b|\brotors?\b|\bcaliper (mounting )?brackets?\b|\bbolts?\b|\bcovers?\b|\bpiston\b|\bbleeder\b|\bboot\b|"
                      r"\bseal\b|\brebuild\b|\bkit\b|measur|digital|vernier|\bmm\b|\binch\b|\bdial\b|"
                      r"\bdecals?\b|\bsram\b|\bshimano\b"),
    "BRAKE PAD": (r"\bbrake pads?\b|\bpads?\b.{0,20}\bbrake\b|\bdisc pads?\b",
                  r"\brotors?\b|\bcaliper|\bshoes?\b|\bwear sensor\b|\bsensor\b|\bshims?\b|\bclips?\b|"
                  r"\bhardware kit\b|\bspreader\b|\bpedal\b"),
    "BRAKE ROTOR": (r"\brotors?\b|\bbrake discs?\b",
                    r"\bpads?\b|\bcaliper|\bdistributor\b|\bcap and rotor\b|\btiller\b|\bshoes?\b|\blens(es)?\b|"
                    r"\blathe\b|\bscrews?\b|\bbolts?\b|\bhub\b|\bmm\b|\bshimano\b|\bsram\b"),
    "CAMSHAFT": (r"\bcam ?shafts?\b",
                 r"\bsensors?\b|\bseals?\b|\bgears?\b|\bsprockets?\b|\bbolts?\b|\bphasers?\b|\bsolenoids?\b|"
                 r"\bactuators?\b|\bbearings?\b|\bplugs?\b|\bsynchronizer\b|\bpulleys?\b|\bretainers?\b|\bplates?\b|"
                 r"\bbridge\b|\bbrackets?\b|\badjusters?\b|\badapters?\b|\binstallation\b|\bhandle\b|\brocker arms?\b|"
                 r"\bgaskets?\b|\bholders?\b|\bandrews\b"),
    "CARBERATOR": (r"\bcarbu?ret(o|e)rs?\b|\bcarb\b",
                   r"\brebuild\b|\bkit\b|\bspacer\b|\bjets?\b|\bfloat\b|\bdiaphragm\b|"
                   r"\blinkage\b|\bcables?\b|\binsulator\b|\bboots?\b|\bbrackets?\b"),
    "CLUTCH PLATE": (r"\bclutch (friction )?(discs?|plates?)\b",
                     r"\bpressure plate\b|\bkit\b|\bflywheel\b|\bbearing\b|\bfork\b|\bcable\b|"
                     r"\bmaster\b|\bslave\b|\balignment\b|\bautomatic transmission\b|\bwaved\b|\bforward clutch\b"),
    "COIL SPRING": (r"\bcoil springs?\b|\bcoil over springs?\b",
                    r"\bspacers?\b|\bisolators?\b|\binsulators?\b|\bcompressor\b|\bstrut assembly\b|"
                    r"\bshocks?\b|\bstruts?\b|\bleveling\b|\blift kit\b|\bbuffers?\b|\bbrackets?\b|\brepair\b|\bseats?\b"),
    "CRANKSHAFT": (r"\bcrank ?shafts?\b",
                   r"\bsensors?\b|\bseals?\b|\bpulleys?\b|\bbolts?\b|\bsprockets?\b|\bgears?\b|\bbalancers?\b|"
                   r"\bbearings?\b|\bkeys?\b|\bwoodruff\b|\bspacers?\b|\bsleeves?\b|\badapters?\b|\bfixtures?\b|\bdrill\b|\bstraighteners?\b|\bdampers?\b|\bhubs?\b"),
    "CYLINDER HEAD": (r"\bcylinder heads?\b",
                      r"\bgaskets?\b|\bbolts?\b|\bstuds?\b|\bcovers?\b|\bset\b|\bkit\b|\bplugs?\b|\btemp|"
                      r"\binserts?\b|\bstands?\b|\bdowels?\b|\btubes?\b|\bactuators?\b|\badd-on\b|\bcompressor\b"),
    "DISTRIBUTOR": (r"\bdistributors?\b",
                    r"\bdistributor (caps?|rotors?)\b|(?<!with )\bcap and rotor\b|o-?ring|\bgear\b|\bhold ?down\b|\bclamp\b|"
                    r"\bwires?\b|\bmodule\b|"
                    r"\bpick-?up\b|\bshaft\b|\bgaskets?\b|\bseals?\b|\bwiring\b"),
    "ENGINE BLOCK": (r"\bengine blocks?\b|\bshort blocks?\b|\blong blocks?\b|\bcylinder blocks?\b",
                     r"\bheaters?\b|\bplugs?\b|\bexpansion\b|\bfreeze\b|\bpaint\b|\bdrain\b|\bstands?\b|"
                     r"\bdowels?\b|\bsleeves?\b|\bgaskets?\b|\bseals?\b|\bhousing\b|\bbolts?\b|\bcovers?\b|"
                     r"\bbrackets?\b|\barp\b|\bstuds?\b"),
    "ENGINE VALVE": (r"\b(intake|exhaust|engine|poppet) valves?\b",
                     r"\bcovers?\b|\bpcv\b|\begr\b|\bgaskets?\b|\bstem seals?\b|\bsprings?\b|\bguides?\b|"
                     r"\blash\b|\blifters?\b|\bbody\b|\bcontrol\b|\bsolenoid\b|\bcheck\b|\bcutout\b|\bthrottle\b|"
                     r"\bvacuum\b|\bmuffler\b|\bpurge\b|\bair intake valves?\b"),
    "FUEL INJECTOR": (r"\binjectors?\b",
                      r"\bo-?rings?\b|\bseals?\b|\bconnectors?\b|\bharness\b|\bpigtails?\b|\bclips?\b|"
                      r"\bspacers?\b|\brail\b|\bnozzle cleaner\b|\bbutton\b|\bbolts?\b|\bmixmizer\b|\bflotool\b|"
                      r"\btest\b|\bnoid\b|\badapters?\b|\bbottle\b|\boil injector\b|\brepair\b|\brebuild\b|\binstallation\b|"
                      r"\binstall kit\b"),
    "FUSE BOX": (r"\bfuse (box|block|panel)\b|\bfuse relay box\b|\b(power|fuse) distribution box\b",
                 r"\bcover only\b|\blid\b|\bfuses? assortment\b|\bfuse kit\b|\bmini fuses\b|\bpuller\b|"
                 r"\b(box|block|panel) (covers?|lids?|brackets?|guards?|protectors?)\b|\bcover fuse\b|"
                 r"\bharness\b|\bguard\b|\bprotector\b|\b(box|block) relays?\b|\bconnectors?\b|\bplugs?\b"),
    "GAS CAP": (r"\b(gas|fuel)( tank)? caps?\b|\bfuel filler caps?\b",
                r"\bdoor\b|\bcover\b|\bstrap\b|\badapter\b|\bhinge\b|\bfunnel\b|\bholders?\b"),
    "HEADLIGHTS": (r"\bhead ?lights?\b|\bhead ?lamps?\b",
                   r"\bbulbs?\b|\bh1\b|\bh3\b|\bh4\b|\bh7\b|\bh11\b|\bh13\b|\b900[1-9]\b|\bhb[1-5]\b|"
                   r"\bd[1-4]s\b|\bhid\b|xenon|conversion kit|\bkit\b|\bcovers?\b|\bprotector\b|\bharness\b|"
                   r"\brelay\b|\bswitch\b|\bbrackets?\b|\badjuster\b|\bsockets?\b|\bpigtail\b|\blens only\b|"
                   r"\bcamping\b|\bhiking\b|\brunning\b|\bforehead\b|\brechargeable\b|\bflashlight\b|"
                   r"\bwasher\b|\bwiper\b|\bdimmer\b|\bfog\b|\bhalo ring\b|\bclips?\b|\bretaining\b|\bretainers?\b"),
    "IDLER ARM": (r"\bidler arms?\b(?! brackets?\b)", r"\bbushing only\b|\bbracket only\b"),
    "IGNITION COIL": (r"\bignition coils?\b|\bcoil packs?\b|\bcoil on plug\b",
                      r"\bspark plugs?\b|\bboots?\b|\bconnectors?\b|\bharness\b|\bpigtail\b|\bwires?\b|"
                      r"\bspring\b|\bresistor\b"),
    "INSTRUMENT CLUSTER": (r"\binstrument clusters?\b|\bgauge clusters?\b|\bspeedometer clusters?\b|"
                           r"\bdigital clusters?\b|\bspeedometer (gauge )?cluster\b",
                           r"\blens\b|\bcovers?\b|\bbulbs?\b|\btrim\b|\bbezel\b|\bribbon\b|\bstepper\b|\bsticker\b|"
                           r"\bface ?plates?\b|\boverlays?\b|\bgauge faces?\b|\bdisplay\b|\blcd\b|\bscreen\b|"
                           r"\bpixel\b|\bboards?\b|\bbattery\b|\brepair\b"),
    "LEAF SPRING": (r"\bleaf springs?\b",
                    r"\bbushings?\b|\bshackles?\b|\bu-?bolts?\b|\bhangers?\b|\bhelpers?\b|\bspacers?\b|"
                    r"\bclamps?\b|\bcenter bolts?\b|\bsliders?\b|\bpads?\b|\bblocks?\b|\binserts?\b|\bbrackets?\b|"
                    r"\bshims?\b|\bplates?\b|\bpins?\b|\bperch(es)?\b|\btubes?\b|\bisolators?\b"),
    "LOWER CONTROL ARM": (r"\bcontrol arms?\b",
                          r"\bupper\b|\bcontrol arm bushings?\b|\bbushing (kit|set|only)\b|\bbolts?\b|\bpress\b|\bball joint only\b|\bmount\b|"
                          r"\bbrackets?\b|\btrailing arms?\b|\bbumpers?\b|\bbumps?\b"),
    "MUFFLER": (r"\bmufflers?\b",
                r"\bear\b|\bhearing\b|\bscarf\b|\b(muffler|exhaust) tips?\b|\btips? only\b|\bclamps?\b|\bhangers?\b|\bdelete\b|\bputty\b|"
                r"\bcement\b|\bbandage\b|\bdeflector\b|\bspark arrestor\b|\bguard\b|\bheat shield\b|"
                r"\bpacking\b|\bsilencer insert\b|\bdb killer\b|\bbaffle\b"),
    "OIL FILTER": (r"\boil filters?\b",
                   r"\bhousing\b|\badapter\b|\bcap\b|\bdrain\b|\brelocation\b|\bsandwich\b|\bcover\b|"
                   r"\bbypass\b|\bmagnet\b|\bfunnel\b|\bdrip\b|\bstand\b|\bcutter\b|\bcrusher\b|\bhousing gasket\b"),
    "OIL PAN": (r"\boil pans?\b|\bengine oil pan\b",
                r"\bdrain\b|\bplugs?\b|\bgaskets?\b|\bbolts?\b|\bdrip\b|\bcatch\b|\bheater\b|\bsealer\b|"
                r"\bfunnel\b|\bmat\b|\bcontainer\b|\bliner\b|\bdipsticks?\b|\btubes?\b|\bbalancers?\b|"
                r"\bpick-?ups?\b|\bscreens?\b|\bheaters?\b"),
    "OIL PRESSURE SENSOR": (r"\boil pressure (sensor|switch|sender|sending unit|transducer|transmitter)s?\b",
                            r"\bgauge\b|\bconnector\b|\bpigtail\b|\bharness\b|\badapter\b|\btransmission\b|\bvtec\b|"
                            r"\bsolenoid\b|\bspool\b"),
    "OVERFLOW TANK": (r"\b(coolant|radiator|overflow|expansion|recovery|reservoir) (tanks?|bottles?|reservoirs?)\b",
                      r"\bwasher\b|\bwindshield\b|\bbrake\b|\bpower steering\b|\bclutch\b|\bfuel\b|\bgas\b|"
                      r"\bvacuum\b|\bcatch can\b|\bhose\b|\bsensor\b|\bcap only\b|\bbracket\b|\bwater tank\b|"
                      r"\bair tank\b|\bmethanol\b|\bcomputer\b|\bpc\b|\bcpu\b|\bliquid cooling\b|"
                      r"\b(tank|reservoir|bottle) (black |white )?caps?\b|\bbleeder\b|\bscrews?\b"),
    "OXYGEN SENSOR": (r"\boxygen sensors?\b|\bo2 sensors?\b|\bair fuel ratio sensors?\b|\blambda sensors?\b|"
                      r"\bafr sensors?\b",
                      r"\bspacers?\b|\bextension\b|\bharness\b|\badapter\b|\bsimulator\b|\b(anti-?)?fouler\b|"
                      r"\beliminator\b|\bconnectors?\b|\bpigtail\b|\bbung\b|\bplug\b|\bwires?\b|\bfinger\b|"
                      r"\bpulse\b|\boximeter\b|\bblood\b|\bcuff\b"),
    "PISTON": (r"\bpistons?\b",
               r"\bcaliper\b|\bbrake\b|\brings?\b|\bpins?\b|\bcompressor\b|\bstop\b|\bpump\b|\bshocks?\b|"
               r"\bstruts?\b|\blift\b|\bsupport\b|\bdoor\b|\btailgate\b|\bhood\b|\bgas spring\b|\bvalve\b|"
               r"\bgun\b|\bairsoft\b|\bchainsaw\b|\bhydraulic\b|\bair cylinder\b|\bclips?\b|\bslap\b"),
    "PRESSURE PLATE": (r"\bpressure plates?\b|\bclutch covers?\b",
                       r"\bkit\b|\bdisc and\b|\bbolts?\b|\bfrisbee\b|\bplate set\b|\bbrake\b"),
    "RADIATOR": (r"\bradiators?\b",
                 r"\bcaps?\b|\bhoses?\b|\bfans?\b|\bflush\b|\bheaters?\b|\bspace\b|\boil filled\b|\belectric\b|"
                 r"\broom\b|\bcovers?\b|\bgrill(e)?\b|\bguards?\b|\bsupports?\b|\bmounts?\b|\bbrackets?\b|"
                 r"\bdrain\b|\bpetcock\b|\bsealant\b|\bcoolant\b|\bfluid\b|\bstop leak\b|\bshroud\b|"
                 r"\bblow gun\b|\bbleed(er|ing)?\b|\bvalve\b|\bplugs?\b|\bclamps?\b|\bseal\b|\bbushings?\b|"
                 r"\breservoir\b|\boverflow\b|\bsensor\b|\bswitch\b|\bthermostat\b|\bcpu\b|\bpc\b"),
    "RADIATOR FAN": (r"\b(radiator|cooling|engine cooling|electric engine) fans?\b|\bfan assembly\b|"
                     r"\b(radiator|cooling) fan motors?\b",
                     r"\bclutch\b|\brelay\b|\bswitch\b|\bresistor\b|\bblower\b|\bcontroller\b|\bthermostat\b|"
                     r"\bcpu\b|\bpc\b|\blaptop\b|\bdesk\b|\bceiling\b|\bbathroom\b|\bexhaust fan\b|\bwindow\b|"
                     r"\btower\b|\bportable\b|\bshroud only\b|\bblade only\b"),
    "RADIATOR HOSE": (r"\bradiator hoses?\b|\bcoolant hoses?\b",
                      r"\bclamps?\b|\bpliers\b|\bheater hose\b|\bconnectors?\b|\bfittings?\b|\bcouplers?\b|\bo-?rings?\b|"
                      r"\bseals?\b|\bgaskets?\b|\btees?\b|\bquick connect\b|\bheaters?\b|\brepair\b|\bt-pipe\b"),
    "RADIO": (r"\bcar (radio|stereo)s?\b|\bstereos? (receiver|head unit)\b|\bhead units?\b|\bdouble din\b|"
              r"\bsingle din\b|\b(car|vehicle|truck) (cd|dvd|mp3|media) (player|receiver)\b|"
              r"\bcarplay (stereo|radio|receiver)s?\b|\b(stereo|radio) for (car|truck)\b",
              r"\bantenna\b|\badapter\b|\bharness\b|\bwiring\b|\bdash kit\b|\bfascia\b|\binstallation kit\b|"
              r"\bkeys\b|\bcamera only\b|\bbrackets?\b|\bmount\b|\bspeakers? only\b|\bamplifier\b|"
              r"(?<!\bin-)(?<!\bin )\bdash\b|\binstall(ation)? (packages?|kits?|solutions?)\b|\bpanel\b|\bframe\b|\bkits?\b|\bsolutions?\b|\bcentric\b|\binterface\b|\bbezel\b|\btrim\b|"
              r"\bcage\b|\bfitting\b|\bfitment\b|\bpocket\b|\bdigitizer\b|\bmounting\b|\bstorage\b|\bmetra\b"),
    "RIM": (r"\brims?\b|\b(alloy|steel|chrome|aluminum|aluminium|replacement|oem|forged) wheels?\b|\bwheel rims?\b",
            r"\bsteering\b|\bbearings?\b|\bhubs?\b|\blug (nuts?|bolts?|wrench)\b|\blocks?\b|\bcovers?\b|\bhub ?caps?\b|\bspacers?\b|"
            r"\badapters?\b|\bbrush\b|\bchocks?\b|\bcasters?\b|\bwagon\b|\bwheelbarrow\b|\bcenter caps?\b|"
            r"\bvalve stems?\b|\bweights?\b|\bbalanc|\brim tape\b|\bprotectors?\b|\bguards?\b|\btrim rings?\b|"
            r"\bliners?\b|\bdolly\b|\bstuds?\b|\btoilet\b|\bglasses\b|\bspectacles\b|"
            r"\bbasketball\b|\bnet\b|\bdrum\b|\bsnare\b|\btubeless\b|\btires? only\b"),
    "SHIFT KNOB": (r"\b(gear ?)?shift(er)? knobs?\b|\bgear knobs?\b|\bgear stick knob\b",
                   r"\bboots? only\b|\bcovers?\b|\bshift(er)? boots?\b|\badapter only\b|\bextender\b|\bcables?\b|"
                   r"\bbushings?\b|\bknob adapters?\b|\bshifter adapters?\b|\badapter kit\b|\bretainers?\b|"
                   r"\brepair\b|\bknob (chrome )?caps?\b|\bside plates?\b"),
    "SIDE MIRROR": (r"\b(side|door|side ?view|power|towing|tow) mirrors?\b|\bmirror assembly\b",
                    r"\bglass only\b|\breplacement glass\b|\bmirror glass\b|\bblind ?spot\b|\bcovers?\b|\bcaps?\b|"
                    r"\bmotor only\b|\bstick-?on\b|\bconvex\b|\brear ?view mirror\b|\bdash ?cam\b|\bcamera\b|"
                    r"\bclip-?on\b|\bextensions?\b|\bwedge\b|\bsignal light only\b|\bgasket\b|\bswitch(es)?\b|\bmarkers?\b|"
                    r"\bclamp-?on\b|\bstrap-?on\b|\bslip-?on\b"),
    "SPARK PLUG": (r"\bspark ?plugs?\b",
                   r"\bwires?\b|\bboots?\b|\bthread\b|\bhole repair\b|\binsert\b|\bnon-?fouler\b|\bcoils?\b|"
                   r"\bwell seals?\b|\bextension\b|\bextractor\b|\bindexing\b|\bwashers?\b|\bcrush\b|\bgap\b|\bcaps?\b"),
    "SPOILER": (r"\bspoilers?\b|\b(rear|trunk|tail|ducktail|gt) wings?\b",
                r"\bfront lip\b|\bchin\b|\bsplitter\b|\bside skirts?\b|\bdiffuser\b|\bair dam\b|\bdeflector\b|"
                r"\bbumper lip\b|\bspoiler alert\b|\bmud flaps?\b|\bwiper\b|\brisers?\b|\bextenders?\b|\bspoiler lights?\b|\bladder rack\b"),
    "STARTER": (r"\bstarters?\b|\bstarter motors?\b",
                r"\bsolenoids?\b|\brelay\b|\bbutton\b|\bswitch\b|\bpush start\b|\bremote\b|\bfire\b|"
                r"\bsourdough\b|\bculture\b|\bkits?\b|\bpacks?\b|\bsets?\b|\bdeck\b|\bbundle\b|\bcharcoal\b|"
                r"\bchimney\b|\bring gear\b|\bbendix\b|\bdrive gear\b|\bbolts?\b|\bshims?\b|\bcables?\b|"
                r"\bpokemon\b|\bguitar\b|\bplants?\b|\bseeds?\b|\byeast\b|\bheat shield\b|\bbrush(es)?\b"),
    "TAILLIGHTS": (r"\btail ?lights?\b|\btail ?lamps?\b|\brear lights?\b|\brear lamps?\b",
                   r"\bbulbs?\b|\b1157\b|\b3157\b|\b7443\b|\b7440\b|\b3156\b|\b194\b|\bsockets?\b|\bharness\b|"
                   r"\bcovers?\b|\bguards?\b|\btow\b|\bwiring\b|\bswitch\b|\blicense plate\b|\bthird brake\b|"
                   r"\b3rd brake\b|\blight bar\b|\bstrip\b|\blens only\b|\breplacement lens\b|\bgaskets?\b|"
                   r"\bbrackets?\b|\bmagnetic\b|\bwireless\b|(?<!with )\bcircuit boards?\b|\bretainers?\b|\bclips?\b"),
    "THERMOSTAT": (r"\bthermostats?\b",
                   r"\bhousing\b|\bsensor\b|\bswitch\b|\bwater heater\b|\bheat(er|ing)?\b|\bfloor\b|"
                   r"\bincubator\b|\breptile\b|\bfridge\b|\brefrigerator\b|\boven\b|\bprogrammable\b|\bdigital\b|"
                   r"\bwireless\b|\bguards?\b|\block box\b|\bbattery\b|\bline voltage\b|\bwifi\b|\bc wire\b|"
                   r"\bthermostat (seals?|o-?rings?)\b|\bseal - thermostat\b|\bcomfort control\b|\bbuttons?\b"),
    "TORQUE CONVERTER": (r"\btorque converters?\b",
                         r"\bbelt\b|\bclutch\b|\bdriver\b|\bdriven\b|\bpulley\b|\bseal\b|\bbolts?\b|\bnuts?\b|"
                         r"\bbushings?\b|\bplugs?\b|\bshims?\b|\bcovers?\b|\bhousing\b|\badapters?\b|\bspacers?\b|\bsleeves?\b|"
                         r"\bflexplate\b|\b\d+ tooth\b|\bbore\b|\bkarts?\b|\btransmission with\b|\bsprings?\b|\bsolenoids?\b|\bcomet\b"),
    "TRANSMISSION": (r"\b(automatic|manual|complete|remanufactured|reman) transmissions?\b|\btransmission assembly\b",
                     r"\bfluid\b|\boil\b|\bfilter\b|\bpan\b|\bgaskets?\b|\bcooler\b|\bmounts?\b|\bjack\b|"
                     r"\bsolenoids?\b|\bsensors?\b|\blines?\b|\bdipstick\b|\bfunnel\b|\bshifter\b|\bcables?\b|"
                     r"\bseals?\b|\bvalve body\b|\brebuild\b|\bkit\b|\bflush\b|\bbike\b|\bderailleur\b|"
                     r"\bcrossmember\b|\bbushings?\b|\bspeed sensor\b|\bmodule\b|\bcontrol\b|\btcm\b|\bbelt\b|"
                     r"\bchain\b|\bbands?\b|\bbearing\b|\bpump\b|\bplugs?\b|\bstop leak\b|\btool\b"),
    "VACUUM BRAKE BOOSTER": (r"\bbrake boosters?\b|\bpower brake boosters?\b|\bvacuum boosters?\b",
                             r"\bcheck valve\b|\bhoses?\b|\bvacuum pump\b|\bgrommet\b|\bseal\b|\bcanister\b|\bsensors?\b"),
    "VALVE LIFTER": (r"\b(valve|hydraulic|roller|engine|flat tappet) lifters?\b|\btappets?\b|\bcam followers?\b",
                     r"\bguides?\b|\bjack\b|\bcar lift\b|\bhood\b|\bweights?\b|\bmagnetic\b|\bpatient\b|"
                     r"\bfurniture\b|\btire\b|\bwheel\b|\bbag\b|\bbreast\b|\bface\b|\bbutt\b|\blift kit\b|"
                     r"\bstraps?\b|\bgloves?\b|\bshoes?\b|\bbelt\b|\bkeeper\b|\bretainer\b|\bpushrods? only\b|\bfuel pump\b"),
    "WATER PUMP": (r"\bwater pumps?\b",
                   r"\bsubmersible\b|\bwell\b|\bsump\b|\btransfer\b|\butility\b|\birrigation\b|\bsolar\b|"
                   r"\bfish\b|\bbottle\b|\bgallon\b|\bdispenser\b|\bdrinking\b|\bfresh water\b|\bboost(er)?\b|"
                   r"\bpressure pump\b|\bpulley only\b|\bgasket only\b|\bpliers\b|\bbelt\b|\bhydroponic\b|"
                   r"\bpool\b|\bsprayer\b|\bcatering\b|\bhot tub\b|\bspa\b|\bpc\b|\bcpu\b|\bliquid cooling\b|"
                   r"\btubes?\b|\bpipes?\b|\bimpeller (repair )?kit\b|\braw (sea|water)\b|\bwater pump pulleys?\b"),
    "WINDOW REGULATOR": (r"\bwindow regulators?\b|\bpower window (motor|regulator)s?\b|\bwindow lift(er)? motors?\b",
                         r"\bswitch(es)?\b|\bcrank handle\b|\bclips? only\b|\brepair kit\b|\bcables? only\b|"
                         r"\bglass\b|\bfelt\b|\bseals?\b|\bwiring\b|\bconnector\b"),
}
# Parts whose name is also a home, garden or other item: they need car words, or these extra
# words that only car versions of the part use.
TYPE_CONTEXT = {
    "BATTERY": r"\bagm\b|\bcca\b|cold cranking|\bgroup (size )?\d+|\bbci\b|starting battery|\bstart-?stop\b|"
               r"automotive|\bcar\b|\btruck\b|\bvehicle\b|\bsuv\b|deep cycle",
    "BRAKE ROTOR": r"\bbrakes?\b|\bdisc\b|\bdrilled\b|\bslotted\b|\bvented\b",
    "CARBERATOR": r"\bcfm\b|\bbarrels?\b|holley|edelbrock|weber|rochester|motorcraft|\bquadrajet\b",
    "DISTRIBUTOR": r"\bignition\b|\bhei\b|\bmsd\b",
    "HEADLIGHTS": r"\bassembly\b|\bprojector\b|\bdriver\b|\bpassenger\b|\bhalogen\b|\boe\b|\breplacement\b|"
                  r"\bpair\b|\bleft\b|\bright\b|\bsmoked?\b",
    "PISTON": r"\b(cast|forged|hypereutectic)\b|\bbore\b|oversize|\bstd\b|\bstandard size\b",
    "RADIO": r"\breceivers?\b|\bstereos?\b|\bplayers?\b|\bhead units?\b|\bbluetooth\b|\bnavigation\b|\bgps\b|"
             r"\bcarplay\b|\bandroid auto\b|\btouch ?screen\b|\bam/fm\b|\bmp3\b|\busb\b",
    "RADIATOR": r"\b(complete|core|rows?|aluminum|aluminium|copper|brass|plastic tank)\b|\bcu\d{3,5}\b",
    "RADIATOR FAN": r"\bradiator\b|\bengine cooling\b",
    "RIM": r"\b\d{2}x\d{1,2}(\.\d)?\b|\b\dx\d{2,3}(\.\d)?\b|\boffset\b|\bbolt pattern\b|\b\d{2} ?(inch|in|\")",
    "STARTER": r"\b(remanufactured|reman|kw|teeth|tooth|rotation|cw|ccw)\b|\b12 ?v\b",
    "TAILLIGHTS": r"\bassembly\b|\bdriver\b|\bpassenger\b|\bbrake light\b|\boe\b|\breplacement\b|\bpair\b|"
                  r"\bleft\b|\bright\b|\bsmoked?\b",
    "THERMOSTAT": r"\bdegrees?\b|\u00b0|\bfahrenheit\b|\bgaskets?\b|\bseal\b",
    "TRANSMISSION": r"\b\d ?-?speed\b|\b4l60|\b4l80|\b700r4\b|\bth[34]00\b",
    "VALVE LIFTER": r"\bhydraulic\b|\broller\b|\bflat tappet\b",
    "WATER PUMP": r"\bgaskets?\b|\bimpeller\b|\bpulley\b|\bcoolant\b",
}

# Spanish searches (the Spanish part of the Shopping Queries data). Only the main names.
RULES_ES = {
    "AIR COMPRESSOR": r"\bcompresor(es)? de (aire acondicionado|a/?c|ac)\b",
    "ALTERNATOR": r"\balternador(es)?\b",
    "BATTERY": r"\bbater[ií]as? (de|para) (coche|carro|auto|moto)\b|\bbater[ií]a coche\b",
    "BRAKE PAD": r"\bpastillas? de freno\b",
    "BRAKE ROTOR": r"\bdiscos? de freno\b",
    "BRAKE CALIPER": r"\bpinzas? de freno\b",
    "CARBERATOR": r"\bcarburador(es)?\b",
    "CLUTCH PLATE": r"\bdiscos? de embrague\b",
    "FUEL INJECTOR": r"\binyector(es)?\b",
    "FUSE BOX": r"\bcaja de fusibles\b",
    "GAS CAP": r"\btap[oó]n (de|del) (dep[oó]sito|combustible|gasolina)\b",
    "HEADLIGHTS": r"\bfaros? (delanteros?|de coche|coche)\b|\bfaros? led coche\b",
    "IGNITION COIL": r"\bbobinas? de encendido\b",
    "OIL FILTER": r"\bfiltros? de aceite\b",
    "OXYGEN SENSOR": r"\bsondas? lambda\b|\bsensor(es)? de ox[ií]geno\b",
    "RADIATOR": r"\bradiador(es)? (de|para) (coche|carro|moto)\b",
    "RADIO": r"\bradios? (de|para) (coche|carro)\b|\bautorradio\b|\bradio coche\b",
    "RIM": r"\bllantas? (de )?aleaci[oó]n\b",
    "SHIFT KNOB": r"\bpomos? (de )?(palanca|cambios?)\b",
    "SIDE MIRROR": r"\bespejos? retrovisor(es)? (exterior|lateral)\b|\bretrovisor(es)? (exterior|lateral)\b",
    "SPARK PLUG": r"\bbuj[ií]as?\b",
    "SPOILER": r"\balerones?\b|\bspoilers?\b",
    "STARTER": r"\bmotor(es)? de arranque\b",
    "TAILLIGHTS": r"\b(pilotos?|luz|luces|faros?) traser(o|a|os|as)\b",
    "WATER PUMP": r"\bbomba de agua (de|para) (coche|motor)\b",
    "WINDOW REGULATOR": r"\belevalunas\b|\belevador(es)? de (cristal|ventana|vidrio)\b",
}
NOT_A_CAR_PART_ES = (r"\bjuguetes?\b|\bbici(cleta)?s?\b|\bpatinete\b|\bherramientas?\b|\bllave\b|\bcargador\b|"
                     r"\badaptador(es)?\b|\bcables?\b|\bsoporte\b|\bmarco\b|\bcarcasa\b|\bfunda\b|\blimpiador\b|"
                     r"reparaci[oó]n|\bbombillas?\b|\bl[aá]mparas?\b|\barrancador\b|\bextractor\b|"
                     r"\bembellecedor\b|\btapa\b|\bswitch\b|"
                     r"\bpegatinas?\b|\bmoto\b(?!r)|\bmotocicleta\b|\bcortac[eé]sped\b|\bgenerador\b")

_COMPILED = {t: (re.compile(a), re.compile(b)) for t, (a, b) in RULES.items()}
_COMPILED_ES = {t: re.compile(a) for t, a in RULES_ES.items()}
_CONTEXT = {t: re.compile(a) for t, a in TYPE_CONTEXT.items()}
_NOT_PART = re.compile(NOT_A_CAR_PART)
_NOT_PART_ES = re.compile(NOT_A_CAR_PART_ES)
_CAR = re.compile(CAR_CONTEXT)
OWN_CONTEXT_ONLY = {"BATTERY", "RADIO"}


def clean_text(text):
    """Lower case, one space, and the 'not included / without ...' phrases removed."""
    t = " ".join(str(text).lower().replace("\u2019", "'").replace("\u201d", '"').split())
    return " ".join(NOT_INCLUDED.sub(" ", t).split())


def mentioned_types(text, lang="en"):
    """Every type whose MAIN words appear, ignoring the 'must not' lists (used to find searches
    that mention a part but ask for something else, like 'oil filter wrench')."""
    t = clean_text(text)
    if lang == "es":
        return sorted(k for k, a in _COMPILED_ES.items() if a.search(t))
    return sorted(k for k, (a, _) in _COMPILED.items() if a.search(t))


def part_type_of(text, lang="en"):
    """The ONE part type the text is about, or None (no type, several types, or not a car part)."""
    t = clean_text(text)
    if lang == "es":
        if _NOT_PART_ES.search(t):
            return None
        hits = [k for k, a in _COMPILED_ES.items() if a.search(t)]
        return hits[0] if len(hits) == 1 else None
    if _NOT_PART.search(t):
        return None
    hits = [k for k, (a, b) in _COMPILED.items()
            if a.search(t) and not b.search(t)
            and (k not in _CONTEXT or _CONTEXT[k].search(t) or (k not in OWN_CONTEXT_ONLY and _CAR.search(t)))]
    return hits[0] if len(hits) == 1 else None


def blocked_for(text, part_type, lang="en"):
    """True when the text names something that is NOT this part (a tool, cover, bulb ...)."""
    t = clean_text(text)
    if lang == "es":
        return bool(_NOT_PART_ES.search(t) or _NOT_PART.search(t))
    return bool(_NOT_PART.search(t) or _COMPILED[part_type][1].search(t))
