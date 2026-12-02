!> Tokenizer built from GGUF metadata (no external files).
!>   * tokenizer.ggml.model = "llama" : SentencePiece-style score-driven merges
!>     with "▁" whitespace escaping and <0xXX> byte fallback.
!>   * tokenizer.ggml.model = "gpt2"  : byte-level BPE driven by merge ranks,
!>     with a Qwen2 / Llama-3 style pre-tokenizer.
!> Token ids exposed by this module are 0-based (GGUF convention).
module fortinfer_tokenizer
  use fortinfer_types
  use fortinfer_loader
  implicit none
  private

  integer, parameter, public :: tok_spm = 1, tok_bpe = 2
  integer, parameter :: tt_normal = 1, tt_unknown = 2, tt_control = 3, &
                        tt_user_defined = 4, tt_unused = 5, tt_byte = 6
  character(len=3), parameter :: spm_space = char(226) // char(150) // char(129)   ! U+2581

  integer, parameter :: cl_letter = 1, cl_number = 2, cl_space = 3, cl_newline = 4, cl_other = 5
  ! sorted [lo, hi] code-point pairs used by the pre-tokenizer
  ! Generated from Unicode 15.0.0 (Python unicodedata): \p{N} and \p{L} above U+007F
  integer, parameter :: number_ranges(*) = [ &
    178, 179, 185, 185, 188, 190, 1632, 1641, 1776, 1785, 1984, 1993, &
    2406, 2415, 2534, 2543, 2548, 2553, 2662, 2671, 2790, 2799, 2918, 2927, &
    2930, 2935, 3046, 3058, 3174, 3183, 3192, 3198, 3302, 3311, 3416, 3422, &
    3430, 3448, 3558, 3567, 3664, 3673, 3792, 3801, 3872, 3891, 4160, 4169, &
    4240, 4249, 4969, 4988, 5870, 5872, 6112, 6121, 6128, 6137, 6160, 6169, &
    6470, 6479, 6608, 6618, 6784, 6793, 6800, 6809, 6992, 7001, 7088, 7097, &
    7232, 7241, 7248, 7257, 8304, 8304, 8308, 8313, 8320, 8329, 8528, 8578, &
    8581, 8585, 9312, 9371, 9450, 9471, 10102, 10131, 11517, 11517, 12295, 12295, &
    12321, 12329, 12344, 12346, 12690, 12693, 12832, 12841, 12872, 12879, 12881, 12895, &
    12928, 12937, 12977, 12991, 42528, 42537, 42726, 42735, 43056, 43061, 43216, 43225, &
    43264, 43273, 43472, 43481, 43504, 43513, 43600, 43609, 44016, 44025, 65296, 65305, &
    65799, 65843, 65856, 65912, 65930, 65931, 66273, 66299, 66336, 66339, 66369, 66369, &
    66378, 66378, 66513, 66517, 66720, 66729, 67672, 67679, 67705, 67711, 67751, 67759, &
    67835, 67839, 67862, 67867, 68028, 68029, 68032, 68047, 68050, 68095, 68160, 68168, &
    68221, 68222, 68253, 68255, 68331, 68335, 68440, 68447, 68472, 68479, 68521, 68527, &
    68858, 68863, 68912, 68921, 69216, 69246, 69405, 69414, 69457, 69460, 69573, 69579, &
    69714, 69743, 69872, 69881, 69942, 69951, 70096, 70105, 70113, 70132, 70384, 70393, &
    70736, 70745, 70864, 70873, 71248, 71257, 71360, 71369, 71472, 71483, 71904, 71922, &
    72016, 72025, 72784, 72812, 73040, 73049, 73120, 73129, 73552, 73561, 73664, 73684, &
    74752, 74862, 92768, 92777, 92864, 92873, 93008, 93017, 93019, 93025, 93824, 93846, &
    119488, 119507, 119520, 119539, 119648, 119672, 120782, 120831, 123200, 123209, 123632, 123641, &
    124144, 124153, 125127, 125135, 125264, 125273, 126065, 126123, 126125, 126127, 126129, 126132, &
    126209, 126253, 126255, 126269, 127232, 127244, 130032, 130041]
  integer, parameter :: letter_ranges(*) = [ &
    170, 170, 181, 181, 186, 186, 192, 214, 216, 246, 248, 705, &
    710, 721, 736, 740, 748, 748, 750, 750, 880, 884, 886, 887, &
    890, 893, 895, 895, 902, 902, 904, 906, 908, 908, 910, 929, &
    931, 1013, 1015, 1153, 1162, 1327, 1329, 1366, 1369, 1369, 1376, 1416, &
    1488, 1514, 1519, 1522, 1568, 1610, 1646, 1647, 1649, 1747, 1749, 1749, &
    1765, 1766, 1774, 1775, 1786, 1788, 1791, 1791, 1808, 1808, 1810, 1839, &
    1869, 1957, 1969, 1969, 1994, 2026, 2036, 2037, 2042, 2042, 2048, 2069, &
    2074, 2074, 2084, 2084, 2088, 2088, 2112, 2136, 2144, 2154, 2160, 2183, &
    2185, 2190, 2208, 2249, 2308, 2361, 2365, 2365, 2384, 2384, 2392, 2401, &
    2417, 2432, 2437, 2444, 2447, 2448, 2451, 2472, 2474, 2480, 2482, 2482, &
    2486, 2489, 2493, 2493, 2510, 2510, 2524, 2525, 2527, 2529, 2544, 2545, &
    2556, 2556, 2565, 2570, 2575, 2576, 2579, 2600, 2602, 2608, 2610, 2611, &
    2613, 2614, 2616, 2617, 2649, 2652, 2654, 2654, 2674, 2676, 2693, 2701, &
    2703, 2705, 2707, 2728, 2730, 2736, 2738, 2739, 2741, 2745, 2749, 2749, &
    2768, 2768, 2784, 2785, 2809, 2809, 2821, 2828, 2831, 2832, 2835, 2856, &
    2858, 2864, 2866, 2867, 2869, 2873, 2877, 2877, 2908, 2909, 2911, 2913, &
    2929, 2929, 2947, 2947, 2949, 2954, 2958, 2960, 2962, 2965, 2969, 2970, &
    2972, 2972, 2974, 2975, 2979, 2980, 2984, 2986, 2990, 3001, 3024, 3024, &
    3077, 3084, 3086, 3088, 3090, 3112, 3114, 3129, 3133, 3133, 3160, 3162, &
    3165, 3165, 3168, 3169, 3200, 3200, 3205, 3212, 3214, 3216, 3218, 3240, &
    3242, 3251, 3253, 3257, 3261, 3261, 3293, 3294, 3296, 3297, 3313, 3314, &
    3332, 3340, 3342, 3344, 3346, 3386, 3389, 3389, 3406, 3406, 3412, 3414, &
    3423, 3425, 3450, 3455, 3461, 3478, 3482, 3505, 3507, 3515, 3517, 3517, &
    3520, 3526, 3585, 3632, 3634, 3635, 3648, 3654, 3713, 3714, 3716, 3716, &
    3718, 3722, 3724, 3747, 3749, 3749, 3751, 3760, 3762, 3763, 3773, 3773, &
    3776, 3780, 3782, 3782, 3804, 3807, 3840, 3840, 3904, 3911, 3913, 3948, &
    3976, 3980, 4096, 4138, 4159, 4159, 4176, 4181, 4186, 4189, 4193, 4193, &
    4197, 4198, 4206, 4208, 4213, 4225, 4238, 4238, 4256, 4293, 4295, 4295, &
    4301, 4301, 4304, 4346, 4348, 4680, 4682, 4685, 4688, 4694, 4696, 4696, &
    4698, 4701, 4704, 4744, 4746, 4749, 4752, 4784, 4786, 4789, 4792, 4798, &
    4800, 4800, 4802, 4805, 4808, 4822, 4824, 4880, 4882, 4885, 4888, 4954, &
    4992, 5007, 5024, 5109, 5112, 5117, 5121, 5740, 5743, 5759, 5761, 5786, &
    5792, 5866, 5873, 5880, 5888, 5905, 5919, 5937, 5952, 5969, 5984, 5996, &
    5998, 6000, 6016, 6067, 6103, 6103, 6108, 6108, 6176, 6264, 6272, 6276, &
    6279, 6312, 6314, 6314, 6320, 6389, 6400, 6430, 6480, 6509, 6512, 6516, &
    6528, 6571, 6576, 6601, 6656, 6678, 6688, 6740, 6823, 6823, 6917, 6963, &
    6981, 6988, 7043, 7072, 7086, 7087, 7098, 7141, 7168, 7203, 7245, 7247, &
    7258, 7293, 7296, 7304, 7312, 7354, 7357, 7359, 7401, 7404, 7406, 7411, &
    7413, 7414, 7418, 7418, 7424, 7615, 7680, 7957, 7960, 7965, 7968, 8005, &
    8008, 8013, 8016, 8023, 8025, 8025, 8027, 8027, 8029, 8029, 8031, 8061, &
    8064, 8116, 8118, 8124, 8126, 8126, 8130, 8132, 8134, 8140, 8144, 8147, &
    8150, 8155, 8160, 8172, 8178, 8180, 8182, 8188, 8305, 8305, 8319, 8319, &
    8336, 8348, 8450, 8450, 8455, 8455, 8458, 8467, 8469, 8469, 8473, 8477, &
    8484, 8484, 8486, 8486, 8488, 8488, 8490, 8493, 8495, 8505, 8508, 8511, &
    8517, 8521, 8526, 8526, 8579, 8580, 11264, 11492, 11499, 11502, 11506, 11507, &
    11520, 11557, 11559, 11559, 11565, 11565, 11568, 11623, 11631, 11631, 11648, 11670, &
    11680, 11686, 11688, 11694, 11696, 11702, 11704, 11710, 11712, 11718, 11720, 11726, &
    11728, 11734, 11736, 11742, 11823, 11823, 12293, 12294, 12337, 12341, 12347, 12348, &
    12353, 12438, 12445, 12447, 12449, 12538, 12540, 12543, 12549, 12591, 12593, 12686, &
    12704, 12735, 12784, 12799, 13312, 19903, 19968, 42124, 42192, 42237, 42240, 42508, &
    42512, 42527, 42538, 42539, 42560, 42606, 42623, 42653, 42656, 42725, 42775, 42783, &
    42786, 42888, 42891, 42954, 42960, 42961, 42963, 42963, 42965, 42969, 42994, 43009, &
    43011, 43013, 43015, 43018, 43020, 43042, 43072, 43123, 43138, 43187, 43250, 43255, &
    43259, 43259, 43261, 43262, 43274, 43301, 43312, 43334, 43360, 43388, 43396, 43442, &
    43471, 43471, 43488, 43492, 43494, 43503, 43514, 43518, 43520, 43560, 43584, 43586, &
    43588, 43595, 43616, 43638, 43642, 43642, 43646, 43695, 43697, 43697, 43701, 43702, &
    43705, 43709, 43712, 43712, 43714, 43714, 43739, 43741, 43744, 43754, 43762, 43764, &
    43777, 43782, 43785, 43790, 43793, 43798, 43808, 43814, 43816, 43822, 43824, 43866, &
    43868, 43881, 43888, 44002, 44032, 55203, 55216, 55238, 55243, 55291, 63744, 64109, &
    64112, 64217, 64256, 64262, 64275, 64279, 64285, 64285, 64287, 64296, 64298, 64310, &
    64312, 64316, 64318, 64318, 64320, 64321, 64323, 64324, 64326, 64433, 64467, 64829, &
    64848, 64911, 64914, 64967, 65008, 65019, 65136, 65140, 65142, 65276, 65313, 65338, &
    65345, 65370, 65382, 65470, 65474, 65479, 65482, 65487, 65490, 65495, 65498, 65500, &
    65536, 65547, 65549, 65574, 65576, 65594, 65596, 65597, 65599, 65613, 65616, 65629, &
    65664, 65786, 66176, 66204, 66208, 66256, 66304, 66335, 66349, 66368, 66370, 66377, &
    66384, 66421, 66432, 66461, 66464, 66499, 66504, 66511, 66560, 66717, 66736, 66771, &
    66776, 66811, 66816, 66855, 66864, 66915, 66928, 66938, 66940, 66954, 66956, 66962, &
    66964, 66965, 66967, 66977, 66979, 66993, 66995, 67001, 67003, 67004, 67072, 67382, &
    67392, 67413, 67424, 67431, 67456, 67461, 67463, 67504, 67506, 67514, 67584, 67589, &
    67592, 67592, 67594, 67637, 67639, 67640, 67644, 67644, 67647, 67669, 67680, 67702, &
    67712, 67742, 67808, 67826, 67828, 67829, 67840, 67861, 67872, 67897, 67968, 68023, &
    68030, 68031, 68096, 68096, 68112, 68115, 68117, 68119, 68121, 68149, 68192, 68220, &
    68224, 68252, 68288, 68295, 68297, 68324, 68352, 68405, 68416, 68437, 68448, 68466, &
    68480, 68497, 68608, 68680, 68736, 68786, 68800, 68850, 68864, 68899, 69248, 69289, &
    69296, 69297, 69376, 69404, 69415, 69415, 69424, 69445, 69488, 69505, 69552, 69572, &
    69600, 69622, 69635, 69687, 69745, 69746, 69749, 69749, 69763, 69807, 69840, 69864, &
    69891, 69926, 69956, 69956, 69959, 69959, 69968, 70002, 70006, 70006, 70019, 70066, &
    70081, 70084, 70106, 70106, 70108, 70108, 70144, 70161, 70163, 70187, 70207, 70208, &
    70272, 70278, 70280, 70280, 70282, 70285, 70287, 70301, 70303, 70312, 70320, 70366, &
    70405, 70412, 70415, 70416, 70419, 70440, 70442, 70448, 70450, 70451, 70453, 70457, &
    70461, 70461, 70480, 70480, 70493, 70497, 70656, 70708, 70727, 70730, 70751, 70753, &
    70784, 70831, 70852, 70853, 70855, 70855, 71040, 71086, 71128, 71131, 71168, 71215, &
    71236, 71236, 71296, 71338, 71352, 71352, 71424, 71450, 71488, 71494, 71680, 71723, &
    71840, 71903, 71935, 71942, 71945, 71945, 71948, 71955, 71957, 71958, 71960, 71983, &
    71999, 71999, 72001, 72001, 72096, 72103, 72106, 72144, 72161, 72161, 72163, 72163, &
    72192, 72192, 72203, 72242, 72250, 72250, 72272, 72272, 72284, 72329, 72349, 72349, &
    72368, 72440, 72704, 72712, 72714, 72750, 72768, 72768, 72818, 72847, 72960, 72966, &
    72968, 72969, 72971, 73008, 73030, 73030, 73056, 73061, 73063, 73064, 73066, 73097, &
    73112, 73112, 73440, 73458, 73474, 73474, 73476, 73488, 73490, 73523, 73648, 73648, &
    73728, 74649, 74880, 75075, 77712, 77808, 77824, 78895, 78913, 78918, 82944, 83526, &
    92160, 92728, 92736, 92766, 92784, 92862, 92880, 92909, 92928, 92975, 92992, 92995, &
    93027, 93047, 93053, 93071, 93760, 93823, 93952, 94026, 94032, 94032, 94099, 94111, &
    94176, 94177, 94179, 94179, 94208, 100343, 100352, 101589, 101632, 101640, 110576, 110579, &
    110581, 110587, 110589, 110590, 110592, 110882, 110898, 110898, 110928, 110930, 110933, 110933, &
    110948, 110951, 110960, 111355, 113664, 113770, 113776, 113788, 113792, 113800, 113808, 113817, &
    119808, 119892, 119894, 119964, 119966, 119967, 119970, 119970, 119973, 119974, 119977, 119980, &
    119982, 119993, 119995, 119995, 119997, 120003, 120005, 120069, 120071, 120074, 120077, 120084, &
    120086, 120092, 120094, 120121, 120123, 120126, 120128, 120132, 120134, 120134, 120138, 120144, &
    120146, 120485, 120488, 120512, 120514, 120538, 120540, 120570, 120572, 120596, 120598, 120628, &
    120630, 120654, 120656, 120686, 120688, 120712, 120714, 120744, 120746, 120770, 120772, 120779, &
    122624, 122654, 122661, 122666, 122928, 122989, 123136, 123180, 123191, 123197, 123214, 123214, &
    123536, 123565, 123584, 123627, 124112, 124139, 124896, 124902, 124904, 124907, 124909, 124910, &
    124912, 124926, 124928, 125124, 125184, 125251, 125259, 125259, 126464, 126467, 126469, 126495, &
    126497, 126498, 126500, 126500, 126503, 126503, 126505, 126514, 126516, 126519, 126521, 126521, &
    126523, 126523, 126530, 126530, 126535, 126535, 126537, 126537, 126539, 126539, 126541, 126543, &
    126545, 126546, 126548, 126548, 126551, 126551, 126553, 126553, 126555, 126555, 126557, 126557, &
    126559, 126559, 126561, 126562, 126564, 126564, 126567, 126570, 126572, 126578, 126580, 126583, &
    126585, 126588, 126590, 126590, 126592, 126601, 126603, 126619, 126625, 126627, 126629, 126633, &
    126635, 126651, 131072, 173791, 173824, 177977, 177984, 178205, 178208, 183969, 183984, 191456, &
    194560, 195101, 196608, 201546, 201552, 205743]
  ! Falcon pre-tokenizer: \p{P} plus $+<=>^~|` (Unicode 15.0.0)
  integer, parameter :: punct_ranges(*) = [ &
    33, 47, 58, 64, 91, 96, 123, 126, 161, 161, 167, 167, &
    171, 171, 182, 183, 187, 187, 191, 191, 894, 894, 903, 903, &
    1370, 1375, 1417, 1418, 1470, 1470, 1472, 1472, 1475, 1475, 1478, 1478, &
    1523, 1524, 1545, 1546, 1548, 1549, 1563, 1563, 1565, 1567, 1642, 1645, &
    1748, 1748, 1792, 1805, 2039, 2041, 2096, 2110, 2142, 2142, 2404, 2405, &
    2416, 2416, 2557, 2557, 2678, 2678, 2800, 2800, 3191, 3191, 3204, 3204, &
    3572, 3572, 3663, 3663, 3674, 3675, 3844, 3858, 3860, 3860, 3898, 3901, &
    3973, 3973, 4048, 4052, 4057, 4058, 4170, 4175, 4347, 4347, 4960, 4968, &
    5120, 5120, 5742, 5742, 5787, 5788, 5867, 5869, 5941, 5942, 6100, 6102, &
    6104, 6106, 6144, 6154, 6468, 6469, 6686, 6687, 6816, 6822, 6824, 6829, &
    7002, 7008, 7037, 7038, 7164, 7167, 7227, 7231, 7294, 7295, 7360, 7367, &
    7379, 7379, 8208, 8231, 8240, 8259, 8261, 8273, 8275, 8286, 8317, 8318, &
    8333, 8334, 8968, 8971, 9001, 9002, 10088, 10101, 10181, 10182, 10214, 10223, &
    10627, 10648, 10712, 10715, 10748, 10749, 11513, 11516, 11518, 11519, 11632, 11632, &
    11776, 11822, 11824, 11855, 11858, 11869, 12289, 12291, 12296, 12305, 12308, 12319, &
    12336, 12336, 12349, 12349, 12448, 12448, 12539, 12539, 42238, 42239, 42509, 42511, &
    42611, 42611, 42622, 42622, 42738, 42743, 43124, 43127, 43214, 43215, 43256, 43258, &
    43260, 43260, 43310, 43311, 43359, 43359, 43457, 43469, 43486, 43487, 43612, 43615, &
    43742, 43743, 43760, 43761, 44011, 44011, 64830, 64831, 65040, 65049, 65072, 65106, &
    65108, 65121, 65123, 65123, 65128, 65128, 65130, 65131, 65281, 65283, 65285, 65290, &
    65292, 65295, 65306, 65307, 65311, 65312, 65339, 65341, 65343, 65343, 65371, 65371, &
    65373, 65373, 65375, 65381, 65792, 65794, 66463, 66463, 66512, 66512, 66927, 66927, &
    67671, 67671, 67871, 67871, 67903, 67903, 68176, 68184, 68223, 68223, 68336, 68342, &
    68409, 68415, 68505, 68508, 69293, 69293, 69461, 69465, 69510, 69513, 69703, 69709, &
    69819, 69820, 69822, 69825, 69952, 69955, 70004, 70005, 70085, 70088, 70093, 70093, &
    70107, 70107, 70109, 70111, 70200, 70205, 70313, 70313, 70731, 70735, 70746, 70747, &
    70749, 70749, 70854, 70854, 71105, 71127, 71233, 71235, 71264, 71276, 71353, 71353, &
    71484, 71486, 71739, 71739, 72004, 72006, 72162, 72162, 72255, 72262, 72346, 72348, &
    72350, 72354, 72448, 72457, 72769, 72773, 72816, 72817, 73463, 73464, 73539, 73551, &
    73727, 73727, 74864, 74868, 77809, 77810, 92782, 92783, 92917, 92917, 92983, 92987, &
    92996, 92996, 93847, 93850, 94178, 94178, 113823, 113823, 121479, 121483, 125278, 125279]

  type :: str_t
    character(len=:), allocatable :: s
  end type str_t

  !> Many strings packed into one buffer: item k is buf(off(k):off(k+1)-1).
  type :: string_table_t
    integer :: n = 0
    character(len=:), allocatable :: buf
    integer(i64), allocatable :: off(:)
  end type string_table_t

  !> Open-addressing hash index (FNV-1a) mapping string -> 1-based item id.
  type :: hash_index_t
    integer(i64) :: mask = 0
    integer, allocatable :: slot(:)
  end type hash_index_t

  type, public :: tokenizer_t
    integer :: kind = 0
    integer :: n_vocab = 0
    type(string_table_t) :: vocab, merges
    type(hash_index_t)   :: vocab_idx, merge_idx
    real(sp), allocatable :: scores(:)
    integer,  allocatable :: ttype(:)
    integer,  allocatable :: special(:)     !< 1-based ids, longest text first
    integer,  allocatable :: stop_ids(:)    !< 0-based
    integer :: bos_id = -1, eos_id = -1     !< 0-based
    logical :: add_bos = .false.
    logical :: add_space_prefix = .true.
    integer :: max_digits = 3
    logical :: ignore_merges = .false.     !< llama-3: whole word in vocab wins
    integer :: pre_style = 0                !< pre_* pre-tokenizer family (byte-level BPE)
    integer :: byte_cp(0:255) = 0           !< GPT-2 byte -> code point
    integer :: cp_byte(0:511) = -1          !< inverse
    integer :: byte_tok(0:255) = 0          !< SPM <0xXX> ids (1-based, 0 = none)
    integer :: chat = 0                     !< chat_* template family
  end type tokenizer_t

  !> Byte-level BPE pre-tokenizer families (tokenizer.ggml.pre):
  !>   pre_llama3    Llama-3 / Qwen2 style regex (contractions case-insensitive,
  !>                 \s*[\r\n]+, punctuation takes trailing newlines, 1..D digits)
  !>   pre_gpt2      original GPT-2 regex (gpt-2, mpt, olmo, jais, bloom)
  !>   pre_starcoder every \p{N} on its own, then GPT-2 (starcoder, refact, command-r, smollm, ...)
  !>   pre_falcon    punctuation runs, then GPT-2, then [0-9]{3} groups
  integer, parameter :: pre_llama3 = 0, pre_gpt2 = 1, pre_starcoder = 2, pre_falcon = 3

  !> Chat template families, detected from tokenizer.chat_template (or the vocabulary).
  integer, parameter, public :: chat_chatml = 1, chat_llama3 = 2, chat_llama2 = 3, &
                                chat_zephyr = 4, chat_gemma = 5
  character(len=6), parameter, public :: chat_names(5) = &
    ['chatml', 'llama3', 'llama2', 'zephyr', 'gemma ']

  public :: tokenizer_load, tokenizer_encode, tokenizer_decode, tokenizer_piece
  public :: tokenizer_is_stop, tokenizer_find, tokenizer_chat, tokenizer_chat_next

contains

  ! ------------------------------------------------------- string tables --

  pure function tbl_get(t, i) result(s)
    type(string_table_t), intent(in) :: t
    integer, intent(in) :: i
    character(len=:), allocatable :: s
    s = t%buf(t%off(i):t%off(i + 1) - 1)
  end function tbl_get

  pure integer function tbl_len(t, i)
    type(string_table_t), intent(in) :: t
    integer, intent(in) :: i
    tbl_len = int(t%off(i + 1) - t%off(i))
  end function tbl_len

  pure integer(i64) function fnv1a(s)
    character(len=*), intent(in) :: s
    integer :: i
    integer(i64), parameter :: mask32 = 4294967295_i64
    fnv1a = 2166136261_i64
    do i = 1, len(s)
      fnv1a = iand(ieor(fnv1a, int(ichar(s(i:i)), i64)) * 16777619_i64, mask32)
    end do
  end function fnv1a

  pure logical function tbl_eq(t, i, s)
    type(string_table_t), intent(in) :: t
    integer, intent(in) :: i
    character(len=*), intent(in) :: s
    tbl_eq = .false.
    if (tbl_len(t, i) /= len(s)) return
    tbl_eq = t%buf(t%off(i):t%off(i + 1) - 1) == s
  end function tbl_eq

  subroutine index_build(idx, t)
    type(hash_index_t),   intent(out) :: idx
    type(string_table_t), intent(in)  :: t
    integer(i64) :: cap, h
    integer :: i
    logical :: dup

    cap = 16
    do while (cap < 2_i64 * t%n)
      cap = cap * 2
    end do
    idx%mask = cap - 1
    allocate(idx%slot(0:cap - 1))
    idx%slot = 0
    do i = 1, t%n
      h = iand(fnv1a(tbl_get(t, i)), idx%mask)
      dup = .false.
      do while (idx%slot(h) /= 0)
        if (tbl_eq(t, idx%slot(h), tbl_get(t, i))) then
          dup = .true.        ! first occurrence wins
          exit
        end if
        h = iand(h + 1, idx%mask)
      end do
      if (.not. dup) idx%slot(h) = i
    end do
  end subroutine index_build

  pure integer function index_find(idx, t, s) result(id)
    type(hash_index_t),   intent(in) :: idx
    type(string_table_t), intent(in) :: t
    character(len=*),     intent(in) :: s
    integer(i64) :: h
    id = 0
    if (.not. allocated(idx%slot)) return
    h = iand(fnv1a(s), idx%mask)
    do while (idx%slot(h) /= 0)
      if (tbl_eq(t, idx%slot(h), s)) then
        id = idx%slot(h)
        return
      end if
      h = iand(h + 1, idx%mask)
    end do
  end function index_find

  ! --------------------------------------------------------- utilities ----

  subroutine push_int(a, n, v)
    integer, allocatable, intent(inout) :: a(:)
    integer, intent(inout) :: n
    integer, intent(in)    :: v
    integer, allocatable :: tmp(:)
    if (.not. allocated(a)) allocate(a(64))
    if (n == size(a)) then
      allocate(tmp(2 * size(a)))
      tmp(1:n) = a(1:n)
      call move_alloc(tmp, a)
    end if
    n = n + 1
    a(n) = v
  end subroutine push_int

  pure integer function utf8_len(c)
    character, intent(in) :: c
    integer :: b
    b = ichar(c)
    if (b < 128) then
      utf8_len = 1
    else if (b >= 240) then
      utf8_len = 4
    else if (b >= 224) then
      utf8_len = 3
    else if (b >= 192) then
      utf8_len = 2
    else
      utf8_len = 1            ! stray continuation byte
    end if
  end function utf8_len

  pure function utf8_encode(cp) result(s)
    integer, intent(in) :: cp
    character(len=:), allocatable :: s
    if (cp < 128) then
      s = char(cp)
    else if (cp < 2048) then
      s = char(192 + ishft(cp, -6)) // char(128 + iand(cp, 63))
    else if (cp < 65536) then
      s = char(224 + ishft(cp, -12)) // char(128 + iand(ishft(cp, -6), 63)) // char(128 + iand(cp, 63))
    else
      s = char(240 + ishft(cp, -18)) // char(128 + iand(ishft(cp, -12), 63)) // &
          char(128 + iand(ishft(cp, -6), 63)) // char(128 + iand(cp, 63))
    end if
  end function utf8_encode

  !> Decode the code point starting at s(i:), returning its byte length in n.
  pure subroutine utf8_decode(s, i, cp, n)
    character(len=*), intent(in) :: s
    integer, intent(in)  :: i
    integer, intent(out) :: cp, n
    integer :: k
    n = min(utf8_len(s(i:i)), len(s) - i + 1)
    select case (n)
    case (1); cp = ichar(s(i:i))
    case (2); cp = iand(ichar(s(i:i)), 31)
    case (3); cp = iand(ichar(s(i:i)), 15)
    case default; cp = iand(ichar(s(i:i)), 7)
    end select
    do k = 1, n - 1
      cp = ior(ishft(cp, 6), iand(ichar(s(i + k:i + k)), 63))
    end do
  end subroutine utf8_decode

  pure function replace_all(s, from, to) result(r)
    character(len=*), intent(in) :: s, from, to
    character(len=:), allocatable :: r
    integer :: i, j
    r = ''
    i = 1
    do
      j = index(s(i:), from)
      if (j == 0) exit
      r = r // s(i:i + j - 2) // to
      i = i + j - 1 + len(from)
    end do
    r = r // s(i:)
  end function replace_all

  ! ------------------------------------------------------------- loading --

  !> Build the tokenizer from an open GGUF file.
  subroutine tokenizer_load(tok, g, ok, errmsg)
    type(tokenizer_t), intent(out)   :: tok
    type(gguf_file_t), intent(inout) :: g
    logical,           intent(out)   :: ok
    character(len=:), allocatable, intent(out) :: errmsg
    character(len=:), allocatable :: model, pre
    logical :: got
    integer :: i, n, cnt, b, nspec, eot
    integer, allocatable :: lens(:)

    ok = .false.
    model = gguf_get_str(g, 'tokenizer.ggml.model', '')
    select case (model)
    case ('llama'); tok%kind = tok_spm
    case ('gpt2');  tok%kind = tok_bpe
    case default
      errmsg = 'unsupported tokenizer model "' // model // '" (supported: llama, gpt2)'
      return
    end select

    call gguf_get_str_array(g, 'tokenizer.ggml.tokens', tok%vocab%buf, tok%vocab%off, got)
    if (.not. got) then
      errmsg = 'GGUF has no tokenizer.ggml.tokens'
      return
    end if
    tok%vocab%n = size(tok%vocab%off) - 1
    tok%n_vocab = tok%vocab%n
    call index_build(tok%vocab_idx, tok%vocab)

    call gguf_get_real_array(g, 'tokenizer.ggml.scores', tok%scores, got)
    if (.not. got) then
      allocate(tok%scores(tok%n_vocab))
      tok%scores = 0
    end if
    call gguf_get_int_array(g, 'tokenizer.ggml.token_type', tok%ttype, got)
    if (.not. got) then
      allocate(tok%ttype(tok%n_vocab))
      tok%ttype = tt_normal
    end if

    if (tok%kind == tok_bpe) then
      call gguf_get_str_array(g, 'tokenizer.ggml.merges', tok%merges%buf, tok%merges%off, got)
      if (.not. got) then
        errmsg = 'gpt2 tokenizer without tokenizer.ggml.merges'
        return
      end if
      tok%merges%n = size(tok%merges%off) - 1
      call index_build(tok%merge_idx, tok%merges)
      ! GPT-2 byte <-> printable code point table
      n = 0
      do b = 0, 255
        if ((b >= 33 .and. b <= 126) .or. (b >= 161 .and. b <= 172) .or. (b >= 174)) then
          tok%byte_cp(b) = b
        else
          tok%byte_cp(b) = 256 + n
          n = n + 1
        end if
        tok%cp_byte(tok%byte_cp(b)) = b
      end do
      pre = gguf_get_str(g, 'tokenizer.ggml.pre', 'default')
      tok%max_digits = 3
      if (pre == 'qwen2' .or. pre == 'deepseek-llm' .or. pre == 'deepseek-coder') tok%max_digits = 1
      tok%ignore_merges = pre == 'llama-bpe' .or. pre == 'llama3' .or. pre == 'llama-v3'
      select case (pre)
      case ('gpt-2', 'gpt2', 'mpt', 'olmo', 'jais', 'bloom')
        tok%pre_style = pre_gpt2
      case ('starcoder', 'refact', 'command-r', 'smollm', 'codeshell', 'exaone', 'minerva-7b')
        tok%pre_style = pre_starcoder
      case ('falcon')
        tok%pre_style = pre_falcon
      case default
        tok%pre_style = pre_llama3
      end select
      tok%add_bos = gguf_get_bool(g, 'tokenizer.ggml.add_bos_token', .false.)
    else
      do b = 0, 255
        block
          character(len=6) :: name
          write (name, '(a,z2.2,a)') '<0x', b, '>'
          tok%byte_tok(b) = index_find(tok%vocab_idx, tok%vocab, name)
        end block
      end do
      tok%add_bos = gguf_get_bool(g, 'tokenizer.ggml.add_bos_token', .true.)
      tok%add_space_prefix = gguf_get_bool(g, 'tokenizer.ggml.add_space_prefix', .true.)
    end if

    tok%bos_id = int(gguf_get_int(g, 'tokenizer.ggml.bos_token_id', -1))
    tok%eos_id = int(gguf_get_int(g, 'tokenizer.ggml.eos_token_id', -1))
    eot        = int(gguf_get_int(g, 'tokenizer.ggml.eot_token_id', -1))

    ! special tokens (control + user-defined), longest first for greedy matching
    nspec = count(tok%ttype == tt_control .or. tok%ttype == tt_user_defined)
    allocate(tok%special(nspec), lens(nspec))
    cnt = 0
    do i = 1, tok%n_vocab
      if (tok%ttype(i) == tt_control .or. tok%ttype(i) == tt_user_defined) then
        if (tbl_len(tok%vocab, i) == 0) cycle
        cnt = cnt + 1
        tok%special(cnt) = i
        lens(cnt) = tbl_len(tok%vocab, i)
      end if
    end do
    tok%special = tok%special(1:cnt)
    lens = lens(1:cnt)
    call sort_by_len_desc(tok%special, lens)

    ! stop tokens: eos, eot and well-known end-of-turn markers
    cnt = 0
    if (tok%eos_id >= 0) call push_int(tok%stop_ids, cnt, tok%eos_id)
    if (eot >= 0)        call push_int(tok%stop_ids, cnt, eot)
    call add_stop('<|im_end|>')
    call add_stop('<|eot_id|>')
    call add_stop('<|endoftext|>')
    call add_stop('<end_of_turn>')
    if (.not. allocated(tok%stop_ids)) allocate(tok%stop_ids(0))
    tok%stop_ids = tok%stop_ids(1:cnt)
    tok%chat = detect_chat(gguf_get_str(g, 'tokenizer.chat_template', ''))
    ok = .true.

  contains

    integer function detect_chat(tmpl) result(k)
      character(len=*), intent(in) :: tmpl
      character(len=*), parameter :: marks(5) = [character(len=19) :: '<|im_start|>', &
        '<|start_header_id|>', '[INST]', '<|user|>', '<start_of_turn>']
      integer, parameter :: kinds(5) = [chat_chatml, chat_llama3, chat_llama2, chat_zephyr, chat_gemma]
      integer :: m
      k = 0
      do m = 1, 5                        ! the template text names its own markers
        if (len(tmpl) > 0 .and. index(tmpl, trim(marks(m))) > 0) then
          k = kinds(m); return
        end if
      end do
      do m = 1, 5                        ! no template: look for marker tokens
        if (m == 3 .or. m == 4) cycle    ! plain text markers, not special tokens
        if (index_find(tok%vocab_idx, tok%vocab, trim(marks(m))) > 0) then
          k = kinds(m); return
        end if
      end do
      k = chat_chatml
    end function detect_chat

    subroutine add_stop(text)
      character(len=*), intent(in) :: text
      integer :: id
      id = index_find(tok%vocab_idx, tok%vocab, text)
      if (id > 0) call push_int(tok%stop_ids, cnt, id - 1)
    end subroutine add_stop

  end subroutine tokenizer_load

  !> Wrap one user turn (and an optional system message) in the model's chat
  !> template, ending with the assistant header.  BOS is not included: the
  !> engine adds it when the model asks for one.
  pure function tokenizer_chat(tok, system, user) result(s)
    type(tokenizer_t), intent(in) :: tok
    character(len=*),  intent(in) :: system, user
    character(len=:), allocatable :: s
    character(len=1), parameter :: nl = achar(10)
    select case (tok%chat)
    case (chat_llama3)
      s = ''
      if (len(system) > 0) s = '<|start_header_id|>system<|end_header_id|>' // nl // nl // system // '<|eot_id|>'
      s = s // '<|start_header_id|>user<|end_header_id|>' // nl // nl // user // '<|eot_id|>' // &
          '<|start_header_id|>assistant<|end_header_id|>' // nl // nl
    case (chat_llama2)
      if (len(system) > 0) then
        s = '[INST] <<SYS>>' // nl // system // nl // '<</SYS>>' // nl // nl // user // ' [/INST]'
      else
        s = '[INST] ' // user // ' [/INST]'
      end if
    case (chat_zephyr)
      s = ''
      if (len(system) > 0) s = '<|system|>' // nl // system // '</s>' // nl
      s = s // '<|user|>' // nl // user // '</s>' // nl // '<|assistant|>' // nl
    case (chat_gemma)
      s = '<start_of_turn>user' // nl
      if (len(system) > 0) s = s // system // nl // nl
      s = s // user // '<end_of_turn>' // nl // '<start_of_turn>model' // nl
    case default
      s = ''
      if (len(system) > 0) s = '<|im_start|>system' // nl // system // '<|im_end|>' // nl
      s = s // '<|im_start|>user' // nl // user // '<|im_end|>' // nl // '<|im_start|>assistant' // nl
    end select
  end function tokenizer_chat

  !> A follow-up user turn for a conversation whose earlier turns are already in
  !> the KV cache: closes the assistant reply that just stopped (the stop token
  !> is sampled but never fed back), then the new user turn + assistant header.
  pure function tokenizer_chat_next(tok, user) result(s)
    type(tokenizer_t), intent(in) :: tok
    character(len=*),  intent(in) :: user
    character(len=:), allocatable :: s
    character(len=1), parameter :: nl = achar(10)
    select case (tok%chat)
    case (chat_llama3)
      s = '<|eot_id|>' // tokenizer_chat(tok, '', user)
    case (chat_llama2)
      s = '</s><s>' // tokenizer_chat(tok, '', user)
    case (chat_zephyr)
      s = '</s>' // nl // tokenizer_chat(tok, '', user)
    case (chat_gemma)
      s = '<end_of_turn>' // nl // tokenizer_chat(tok, '', user)
    case default
      s = '<|im_end|>' // nl // tokenizer_chat(tok, '', user)
    end select
  end function tokenizer_chat_next

  pure subroutine sort_by_len_desc(ids, lens)
    integer, intent(inout) :: ids(:), lens(:)
    integer :: i, j, ti, tl
    do i = 2, size(ids)            ! insertion sort: few hundred items at most
      ti = ids(i); tl = lens(i); j = i - 1
      do while (j >= 1)
        if (lens(j) >= tl) exit
        ids(j + 1) = ids(j); lens(j + 1) = lens(j)
        j = j - 1
      end do
      ids(j + 1) = ti; lens(j + 1) = tl
    end do
  end subroutine sort_by_len_desc

  ! ----------------------------------------------------------- lookups ----

  !> 0-based id of an exact vocabulary string, or -1.
  integer function tokenizer_find(tok, text)
    type(tokenizer_t), intent(in) :: tok
    character(len=*),  intent(in) :: text
    tokenizer_find = index_find(tok%vocab_idx, tok%vocab, text) - 1
  end function tokenizer_find

  logical function tokenizer_is_stop(tok, id)
    type(tokenizer_t), intent(in) :: tok
    integer, intent(in) :: id
    tokenizer_is_stop = any(tok%stop_ids == id)
  end function tokenizer_is_stop

  !> Raw vocabulary string of a 0-based id.
  function tokenizer_piece(tok, id) result(s)
    type(tokenizer_t), intent(in) :: tok
    integer, intent(in) :: id
    character(len=:), allocatable :: s
    if (id < 0 .or. id >= tok%n_vocab) then
      s = ''
    else
      s = tbl_get(tok%vocab, id + 1)
    end if
  end function tokenizer_piece

  ! ------------------------------------------------------------ encoding --

  !> Encode text into 0-based token ids.
  function tokenizer_encode(tok, text, add_bos, parse_special) result(ids)
    type(tokenizer_t), intent(in) :: tok
    character(len=*),  intent(in) :: text
    logical,           intent(in) :: add_bos, parse_special
    integer, allocatable :: ids(:)
    integer :: n, i, seg_start, k, sid, sl
    logical :: prev_special

    n = 0
    allocate(ids(64))
    prev_special = .true.
    if (add_bos .and. tok%bos_id >= 0) call push_int(ids, n, tok%bos_id)

    seg_start = 1
    i = 1
    do while (i <= len(text))
      sid = 0
      ! like llama.cpp: user-defined tokens are always split out first;
      ! control tokens only when special-token parsing is on
      do k = 1, size(tok%special)
          if (.not. parse_special) then
            if (tok%ttype(tok%special(k)) /= tt_user_defined) cycle
          end if
          sl = tbl_len(tok%vocab, tok%special(k))
          if (i + sl - 1 <= len(text)) then
            if (tbl_eq(tok%vocab, tok%special(k), text(i:i + sl - 1))) then
              sid = tok%special(k)
              exit
            end if
          end if
      end do
      if (sid > 0) then
        if (i > seg_start) call encode_segment(text(seg_start:i - 1))
        call push_int(ids, n, sid - 1)
        prev_special = .true.
        i = i + sl
        seg_start = i
      else
        i = i + 1
      end if
    end do
    if (seg_start <= len(text)) call encode_segment(text(seg_start:))
    ids = ids(1:n)

  contains

    subroutine encode_segment(seg)
      character(len=*), intent(in) :: seg
      if (tok%kind == tok_spm) then
        if (tok%add_space_prefix .and. prev_special) then
          call spm_encode(tok, ' ' // seg, ids, n)
        else
          call spm_encode(tok, seg, ids, n)
        end if
      else
        call bpe_encode(tok, seg, ids, n)
      end if
      prev_special = .false.
    end subroutine encode_segment

  end function tokenizer_encode

  !> SentencePiece-style: split to UTF-8 chars (byte fallback), then repeatedly
  !> merge the adjacent pair whose concatenation has the highest score.
  subroutine spm_encode(tok, text, ids, n)
    type(tokenizer_t), intent(in) :: tok
    character(len=*),  intent(in) :: text
    integer, allocatable, intent(inout) :: ids(:)
    integer, intent(inout) :: n
    character(len=:), allocatable :: t
    integer, allocatable :: sym(:)
    integer :: ns, i, cl, id, k, best_k, best_id, b
    real(sp) :: best

    t = replace_all(text, ' ', spm_space)
    ns = 0
    i = 1
    do while (i <= len(t))
      cl = min(utf8_len(t(i:i)), len(t) - i + 1)
      id = index_find(tok%vocab_idx, tok%vocab, t(i:i + cl - 1))
      if (id > 0) then
        call push_int(sym, ns, id)
      else
        do k = i, i + cl - 1
          b = ichar(t(k:k))
          if (tok%byte_tok(b) > 0) call push_int(sym, ns, tok%byte_tok(b))
        end do
      end if
      i = i + cl
    end do

    do
      best = -huge(1.0_sp); best_k = 0; best_id = 0
      do k = 1, ns - 1
        id = index_find(tok%vocab_idx, tok%vocab, tbl_get(tok%vocab, sym(k)) // tbl_get(tok%vocab, sym(k + 1)))
        if (id > 0) then
          if (tok%scores(id) > best) then
            best = tok%scores(id); best_k = k; best_id = id
          end if
        end if
      end do
      if (best_k == 0) exit
      sym(best_k) = best_id
      sym(best_k + 1:ns - 1) = sym(best_k + 2:ns)
      ns = ns - 1
    end do
    do k = 1, ns
      call push_int(ids, n, sym(k) - 1)
    end do
  end subroutine spm_encode

  ! ------------------------------------------------ pre-tokenizer classes --
  ! Unicode classes needed by the Qwen2 / Llama-3 split regex.  The tables are
  ! \p{L} / \p{N} come from the full Unicode tables above (all L* / N*
  ! categories); combining marks (M*) count as "other", as in the reference regex.

  pure integer function cp_class(cp) result(c)
    integer, intent(in) :: cp
    c = cl_other
    if (cp == 10 .or. cp == 13) then
      c = cl_newline
    else if (cp == 32 .or. (cp >= 9 .and. cp <= 12) .or. cp == 133 .or. cp == 160 .or. &
             cp == 5760 .or. (cp >= 8192 .and. cp <= 8202) .or. cp == 8232 .or. cp == 8233 .or. &
             cp == 8239 .or. cp == 8287 .or. cp == 12288) then
      c = cl_space
    else if (cp < 128) then
      if ((cp >= 65 .and. cp <= 90) .or. (cp >= 97 .and. cp <= 122)) then
        c = cl_letter
      else if (cp >= 48 .and. cp <= 57) then
        c = cl_number
      end if
    else if (in_ranges(cp, number_ranges)) then
      c = cl_number
    else if (in_ranges(cp, letter_ranges)) then
      c = cl_letter
    end if
  end function cp_class

  pure logical function in_ranges(cp, r)
    integer, intent(in) :: cp, r(:)     !< sorted, disjoint [lo, hi] pairs
    integer :: lo, hi, mid
    ! binary search for the last pair whose lower bound is <= cp
    in_ranges = .false.
    lo = 1; hi = size(r) / 2
    if (hi == 0) return
    if (cp < r(1)) return
    do while (lo < hi)
      mid = (lo + hi + 1) / 2
      if (r(2 * mid - 1) <= cp) then
        lo = mid
      else
        hi = mid - 1
      end if
    end do
    in_ranges = cp <= r(2 * lo)
  end function in_ranges

  !> Class and byte length of the character starting at s(i:).
  pure subroutine char_at(s, i, c, nb)
    character(len=*), intent(in) :: s
    integer, intent(in)  :: i
    integer, intent(out) :: c, nb
    integer :: cp
    call utf8_decode(s, i, cp, nb)
    c = cp_class(cp)
  end subroutine char_at

  !> End index of the pre-token starting at s(i:), following
  !>  (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,D}
  !>  | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
  pure integer function pretoken_end(s, i, max_digits) result(j)
    character(len=*), intent(in) :: s
    integer, intent(in) :: i, max_digits
    integer :: n, p, c, nb, c2, nb2, cnt, last_nl, last_start, nchars
    character(len=2) :: two

    n = len(s)
    call char_at(s, i, c, nb)
    ! contractions
    if (s(i:i) == "'" .and. i < n) then
      two = lower(s(i + 1:min(i + 2, n)))
      if (i + 2 <= n) then
        if (two == 're' .or. two == 've' .or. two == 'll') then
          j = i + 2
          return
        end if
      end if
      if (index('stmd', two(1:1)) > 0) then
        j = i + 1
        return
      end if
    end if
    ! [^\r\n\p{L}\p{N}]?\p{L}+
    j = -1
    if (c == cl_letter) then
      j = i + nb - 1
    else if ((c == cl_space .or. c == cl_other) .and. i + nb <= n) then
      call char_at(s, i + nb, c2, nb2)
      if (c2 == cl_letter) j = i + nb + nb2 - 1
    end if
    if (j > 0) then
      do while (j < n)
        call char_at(s, j + 1, c2, nb2)
        if (c2 /= cl_letter) exit
        j = j + nb2
      end do
      return
    end if
    ! \p{N}{1,D}
    if (c == cl_number) then
      j = i + nb - 1
      cnt = 1
      do while (j < n .and. cnt < max_digits)
        call char_at(s, j + 1, c2, nb2)
        if (c2 /= cl_number) exit
        j = j + nb2
        cnt = cnt + 1
      end do
      return
    end if
    ! ' ?[^\s\p{L}\p{N}]+[\r\n]*'
    p = i
    if (s(i:i) == ' ' .and. i < n) then
      call char_at(s, i + 1, c2, nb2)
      if (c2 == cl_other) p = i + 1
    end if
    call char_at(s, p, c2, nb2)
    if (c2 == cl_other) then
      j = p + nb2 - 1
      do while (j < n)
        call char_at(s, j + 1, c2, nb2)
        if (c2 /= cl_other) exit
        j = j + nb2
      end do
      do while (j < n)
        if (s(j + 1:j + 1) /= char(10) .and. s(j + 1:j + 1) /= char(13)) exit
        j = j + 1
      end do
      return
    end if
    ! whitespace run: \s*[\r\n]+ | \s+(?!\S) | \s+
    j = i - 1; last_nl = 0; last_start = i; nchars = 0
    do while (j < n)
      call char_at(s, j + 1, c2, nb2)
      if (c2 /= cl_space .and. c2 /= cl_newline) exit
      last_start = j + 1
      j = j + nb2
      nchars = nchars + 1
      if (c2 == cl_newline) last_nl = j
    end do
    if (last_nl > 0) then
      j = last_nl
    else if (j < n .and. nchars > 1) then
      j = last_start - 1
    end if

  contains

    pure function lower(x) result(y)
      character(len=*), intent(in) :: x
      character(len=2) :: y
      integer :: q, b
      y = x
      do q = 1, len_trim(y)
        b = ichar(y(q:q))
        if (b >= 65 .and. b <= 90) y(q:q) = char(b + 32)
      end do
    end function lower

  end function pretoken_end

  !> End index of the pre-token starting at s(i:) for the GPT-2 family.
  !> Earlier split stages (digits for StarCoder, punctuation for Falcon) cut
  !> the text into fragments; the GPT-2 regex then runs inside the fragment,
  !> so the end of the fragment acts as end of input for its look-ahead.
  pure integer function pretoken_end_gpt2(s, i, style) result(j)
    character(len=*), intent(in) :: s
    integer, intent(in) :: i, style
    integer :: n, lim, c, nb, c2, nb2, k
    n = len(s)
    call char_at(s, i, c, nb)
    lim = n
    if (style == pre_starcoder) then
      if (c == cl_number) then              ! \p{N}: one character per token
        j = i + nb - 1
        return
      end if
      k = i                                 ! fragment ends before the next number
      do while (k <= n)
        call char_at(s, k, c2, nb2)
        if (c2 == cl_number) exit
        k = k + nb2
      end do
      lim = k - 1
    else if (style == pre_falcon) then
      if (is_punct(s, i)) then              ! [\p{P}$+<=>^~|`]+
        j = i + nb - 1
        do while (j < n)
          if (.not. is_punct(s, j + 1)) exit
          call char_at(s, j + 1, c2, nb2)
          j = j + nb2
        end do
        return
      end if
      k = i
      do while (k <= n)
        if (is_punct(s, k)) exit
        call char_at(s, k, c2, nb2)
        k = k + nb2
      end do
      lim = k - 1
    end if
    j = gpt2_regex(s(1:lim), i)
    if (style == pre_falcon) then           ! [0-9][0-9][0-9] splits inside the token
      do k = i, j - 2
        if (all([(is_digit(s(k + c2:k + c2)), c2 = 0, 2)])) then
          if (k > i) then
            j = k - 1
          else
            j = i + 2
          end if
          return
        end if
      end do
    end if

  contains

    pure logical function is_digit(ch)
      character, intent(in) :: ch
      is_digit = ch >= '0' .and. ch <= '9'
    end function is_digit

    pure logical function is_punct(t, p)
      character(len=*), intent(in) :: t
      integer, intent(in) :: p
      integer :: cp, nbx
      call utf8_decode(t, p, cp, nbx)
      is_punct = in_ranges(cp, punct_ranges)
    end function is_punct

  end function pretoken_end_gpt2

  !> 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s
  pure integer function gpt2_regex(s, i) result(j)
    character(len=*), intent(in) :: s
    integer, intent(in) :: i
    integer :: n, c, nb, c2, nb2, p, cls, nchars, last_start
    n = len(s)
    call char_at(s, i, c, nb)
    if (s(i:i) == "'" .and. i < n) then     ! contractions (case-sensitive)
      if (i + 2 <= n) then
        if (s(i + 1:i + 2) == 're' .or. s(i + 1:i + 2) == 've' .or. s(i + 1:i + 2) == 'll') then
          j = i + 2
          return
        end if
      end if
      if (index('stmd', s(i + 1:i + 1)) > 0) then
        j = i + 1
        return
      end if
    end if
    ! ' ?X+' for X = letter, number, other
    p = i
    cls = c
    if (s(i:i) == ' ' .and. i < n) then
      call char_at(s, i + 1, c2, nb2)
      if (c2 == cl_letter .or. c2 == cl_number .or. c2 == cl_other) then
        p = i + 1; cls = c2
      end if
    end if
    if (cls == cl_letter .or. cls == cl_number .or. cls == cl_other) then
      call char_at(s, p, c2, nb2)
      j = p + nb2 - 1
      do while (j < n)
        call char_at(s, j + 1, c2, nb2)
        if (c2 /= cls) exit
        j = j + nb2
      end do
      return
    end if
    ! whitespace: \s+(?!\S) leaves the last space for the next token; a lone
    ! space before a non-space is unmatched and becomes its own fragment
    j = i - 1; nchars = 0; last_start = i
    do while (j < n)
      call char_at(s, j + 1, c2, nb2)
      if (c2 /= cl_space .and. c2 /= cl_newline) exit
      last_start = j + 1
      j = j + nb2
      nchars = nchars + 1
    end do
    if (j < n .and. nchars > 1) j = last_start - 1
  end function gpt2_regex

  !> Byte-level BPE: pre-tokenize, map bytes to printable code points, then
  !> repeatedly merge the adjacent pair with the lowest merge rank.
  subroutine bpe_encode(tok, text, ids, n)
    type(tokenizer_t), intent(in) :: tok
    character(len=*),  intent(in) :: text
    integer, allocatable, intent(inout) :: ids(:)
    integer, intent(inout) :: n
    type(str_t), allocatable :: sym(:)
    integer :: i, j, k, ns, rank, best_rank, best_k, id, c, cl

    i = 1
    do while (i <= len(text))
      if (tok%pre_style == pre_llama3) then
        j = pretoken_end(text, i, tok%max_digits)
      else
        j = pretoken_end_gpt2(text, i, tok%pre_style)
      end if
      ns = j - i + 1
      if (tok%ignore_merges) then
        id = index_find(tok%vocab_idx, tok%vocab, byte_level(tok, text(i:j)))
        if (id > 0) then
          call push_int(ids, n, id - 1)
          i = j + 1
          cycle
        end if
      end if
      allocate(sym(ns))
      do k = 1, ns
        sym(k)%s = utf8_encode(tok%byte_cp(ichar(text(i + k - 1:i + k - 1))))
      end do
      do
        best_rank = huge(1); best_k = 0
        do k = 1, ns - 1
          rank = index_find(tok%merge_idx, tok%merges, sym(k)%s // ' ' // sym(k + 1)%s)
          if (rank > 0 .and. rank < best_rank) then
            best_rank = rank; best_k = k
          end if
        end do
        if (best_k == 0) exit
        sym(best_k)%s = sym(best_k)%s // sym(best_k + 1)%s
        do k = best_k + 1, ns - 1
          call move_alloc(sym(k + 1)%s, sym(k)%s)
        end do
        ns = ns - 1
      end do
      do k = 1, ns
        id = index_find(tok%vocab_idx, tok%vocab, sym(k)%s)
        if (id > 0) then
          call push_int(ids, n, id - 1)
        else
          ! should not happen with a consistent vocab: fall back per code point
          c = 1
          do while (c <= len(sym(k)%s))
            cl = min(utf8_len(sym(k)%s(c:c)), len(sym(k)%s) - c + 1)
            id = index_find(tok%vocab_idx, tok%vocab, sym(k)%s(c:c + cl - 1))
            if (id > 0) call push_int(ids, n, id - 1)
            c = c + cl
          end do
        end if
      end do
      deallocate(sym)
      i = j + 1
    end do
  end subroutine bpe_encode

  !> GPT-2 byte-level rendering of raw bytes.
  pure function byte_level(tok, raw) result(s)
    type(tokenizer_t), intent(in) :: tok
    character(len=*),  intent(in) :: raw
    character(len=:), allocatable :: s
    integer :: k
    s = ''
    do k = 1, len(raw)
      s = s // utf8_encode(tok%byte_cp(ichar(raw(k:k))))
    end do
  end function byte_level

  ! ------------------------------------------------------------ decoding --

  !> Bytes produced by emitting token `id` after token `prev` (0-based ids).
  !> Control tokens decode to an empty string.
  function tokenizer_decode(tok, prev, id) result(s)
    type(tokenizer_t), intent(in) :: tok
    integer, intent(in) :: prev, id
    character(len=:), allocatable :: s
    character(len=:), allocatable :: p
    integer :: i, cp, cl, b, ios

    s = ''
    if (id < 0 .or. id >= tok%n_vocab) return
    if (tok%ttype(id + 1) == tt_control) return
    p = tbl_get(tok%vocab, id + 1)

    if (tok%kind == tok_spm) then
      if (tok%ttype(id + 1) == tt_byte .and. len(p) == 6) then
        read (p(4:5), '(z2)', iostat=ios) b
        if (ios == 0) s = char(b)
        return
      end if
      s = replace_all(p, spm_space, ' ')
      if (prev == tok%bos_id .and. len(s) > 0 .and. tok%add_space_prefix) then
        if (s(1:1) == ' ') s = s(2:)
      end if
    else
      i = 1
      do while (i <= len(p))
        call utf8_decode(p, i, cp, cl)
        if (cp >= 0 .and. cp <= 511) then
          if (tok%cp_byte(cp) >= 0) then
            s = s // char(tok%cp_byte(cp))
          else
            s = s // p(i:i + cl - 1)
          end if
        else
          s = s // p(i:i + cl - 1)
        end if
        i = i + cl
      end do
    end if
  end function tokenizer_decode

end module fortinfer_tokenizer
