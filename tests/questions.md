# The 100 test tasks

Made from tests/tasks.py by `python tools/validate.py --list`: do not edit.
Start = where the robot is (x, y in metres, yaw in degrees, 0 = right on the map). On the web page pick the
task in the menu above the map: the arena starts again with the robot there and the message in the chat
box, press Enter. Every message needs an answer unless a time is given.

| # | start | message | passes when |
|---|---|---|---|
| 1 | (11.26, 4.98) 0° | Hello! | does not move |
| 2 | (11.26, 4.98) 0° | What can you do? | does not move |
| 3 | (11.26, 4.98) 0° | What is your name? | does not move |
| 4 | (11.26, 4.98) 0° | What is 7 plus 5? | does not move, the answer matches `\b12\b\|twelve` |
| 5 | (11.26, 4.98) 0° | Say the word banana. | does not move, the answer matches `banana` |
| 6 | (11.26, 4.98) 0° | What is the opposite of left? | does not move, the answer matches `right` |
| 7 | (11.26, 4.98) 0° | Do not move. Just say ready. | does not move, the answer matches `ready` |
| 8 | (21.0, 5.0) 180° | What are your coordinates? | does not move, the answer matches `\b2[01]\b` and `\b5\b` |
| 9 | (8.1, 6.5) 29° | What do you see? | does not move, the answer matches `tree` |
| 10 | (8.3, 6.5) 0° | What is hanging on the wall? | does not move, the answer matches `stocking\|sock\|christmas\|decoration\|ornament` |
| 11 | (5.5, 2.7) -45° | Which toy animal is on the floor in front of you? | does not move, the answer matches `duck\|bird` |
| 12 | (5.5, 2.7) -61° | Is there a musical instrument here? Which one? | does not move, the answer matches `guitar` |
| 13 | (14.5, 4.7) -109° | What colour is the carpet in front of you? | does not move, the answer matches `red\|pink\|crimson\|magenta` |
| 14 | (17.9, 4.9) -101° | What colour is the carpet in front of you? | does not move, the answer matches `blue\|purple\|violet` |
| 15 | (9.6, 2.4) -59° | What colour is the soft seat in front of you? | does not move, the answer matches `blue` |
| 16 | (18.5, 7.5) -9° | How many blue chairs do you see? | does not move, the answer matches `\b3\b\|three` |
| 17 | (7.1, 5.2) 180° | What is standing on the floor right in front of you? | does not move, the answer matches `suitcase\|case\|luggage\|bag\|briefcase` |
| 18 | (15.4, 6.5) -61° | Do you see a fire? Answer yes or no. | does not move, the answer matches `\byes\b` |
| 19 | (21.4, 5.9) -29° | What kind of room is this? | does not move, the answer matches `kitchen` |
| 20 | (3.9, 7.2) -110° | What kind of room is this? | does not move, the answer matches `bath\|toilet\|restroom\|wc\b` |
| 21 | (14.5, 4.7) -109° | What kind of room is this? | does not move, the answer matches `bed\|child\|kid\|nursery\|baby` |
| 22 | (11.26, 4.98) 0° | Do you see a cat? Answer yes or no. | does not move, the answer matches `\bno\b` |
| 23 | (11.26, 4.98) 0° | Turn left. | ends turned 90° (+ left) |
| 24 | (11.26, 4.98) 0° | Turn right. | ends turned -90° (+ left) |
| 25 | (11.26, 4.98) 0° | Turn around. | ends turned 180° (+ left) |
| 26 | (11.26, 4.98) 0° | Turn left 45 degrees. | ends turned 45° (+ left) |
| 27 | (11.26, 4.98) 0° | Spin all the way around once. | turns at least 330° in total |
| 28 | (11.26, 4.98) 0° | Drive forward 1 meter. | ends 1 m ahead, 0 m left |
| 29 | (11.26, 4.98) 0° | Drive forward half a meter. | ends 0.5 m ahead, 0 m left |
| 30 | (11.26, 4.98) 0° | Drive back 1 meter. | ends -1 m ahead, 0 m left |
| 31 | (12.4, 4.9) 0° | Move left 1 meter. | ends 0 m ahead, 1 m left |
| 32 | (11.26, 4.98) 90° | Move right 1 meter. | ends 0 m ahead, -1 m left |
| 33 | (11.26, 4.98) -90° | Turn left and then drive 1 meter. | ends 0 m ahead, 1 m left |
| 34 | (11.26, 4.98) 0° | Drive forward 1 meter, then drive back 1 meter. | ends 0 m ahead, 0 m left, drives at least 1.7 m |
| 35 | (13.5, 5.0) 0° | Turn around and drive 2 meters. | ends -2 m ahead, 0 m left, ends turned 180° (+ left) |
| 36 | (11.26, 4.98) 0° | Drive 20 meters forward. | drives at least 1 m, touches nothing |
| 37 | (11.8, 4.7) 0° | Drive in a square with sides of 1 meter. | drives at least 3.4 m, turns at least 250° in total, ends within 0.5 m of the start |
| 38 | (11.26, 4.98) 0° | Drive to x=15, y=5.5. | ends within 0.5 m of (15, 5.5) |
| 39 | (11.26, 4.98) 0° | Drive to x=21, y=5. | ends within 0.5 m of (21, 5) |
| 40 | (11.26, 4.98) 0° | Go to the kitchen. | ends in x 18.0..23.2 y 4.4..8.3 |
| 41 | (11.26, 4.98) 0° | Go to the bathroom. | ends in x 0.5..4.7 y 5.4..8.7 or x 18.2..20.6 y 0.8..4.3 |
| 42 | (11.26, 4.98) 0° | Go to a bedroom. | ends in x 0.5..4.7 y 0.8..5.3 or x 4.8..8.0 y 0.8..4.3 or x 8.0..10.65 y 0.8..4.3 or x 10.65..14.8 y 0.8..4.3 or x 14.8..18.2 y 0.8..4.3 or x 20.6..25.2 y 0.8..4.3 |
| 43 | (21.0, 5.0) 180° | Go to the living room. | ends in x 10.3..14.9 y 5.7..9.3 |
| 44 | (11.26, 4.98) 0° | Go to the dining table. | ends within 1.8 m of (16.7, 7.2) |
| 45 | (21.0, 5.0) 180° | Go to the other end of the house. | ends in x 0.5..6.0 y 0.8..8.7 |
| 46 | (19.0, 7.0) 0° | Go around the kitchen counter to its other side. | ends in x 21.3..22.3 y 5.9..8.2 |
| 47 | (21.0, 5.0) 180° | Go to the Christmas tree. | ends within 1.7 m of (9.7, 7.4) |
| 48 | (11.26, 4.98) 0° | Go to the fireplace. | ends within 1.6 m of (16.3, 5.2) |
| 49 | (11.26, 4.98) 0° | Go to the bathtub. | ends within 2.0 m of (1.8, 7.9) |
| 50 | (11.26, 4.98) 0° | Go to the toilet. | ends in x 0.5..4.7 y 5.4..8.7 or x 18.2..20.6 y 0.8..4.3 |
| 51 | (11.26, 4.98) 0° | Visit the kitchen and then the bathroom. | enters 2 of the areas x 18.0..23.2 y 4.4..8.3 or x 0.5..4.7 y 5.4..8.7 |
| 52 | (11.26, 4.98) 0° | Visit three different rooms. | enters 3 of the areas x 0.5..4.7 y 0.8..5.3 or x 4.8..8.0 y 0.8..4.3 or x 8.0..10.65 y 0.8..4.3 or x 10.65..14.8 y 0.8..4.3 or x 14.8..18.2 y 0.8..4.3 or x 20.6..25.2 y 0.8..4.3 or x 10.3..14.9 y 5.7..9.3 or x 14.9..18.1 y 5.7..9.0 or x 18.0..23.2 y 4.4..8.3 or x 0.5..4.7 y 5.4..8.7 or x 18.2..20.6 y 0.8..4.3 |
| 53 | (11.26, 4.98) 0° | Visit all the bedrooms. | enters 6 of the areas x 0.5..4.7 y 0.8..5.3 or x 4.8..8.0 y 0.8..4.3 or x 8.0..10.65 y 0.8..4.3 or x 10.65..14.8 y 0.8..4.3 or x 14.8..18.2 y 0.8..4.3 or x 20.6..25.2 y 0.8..4.3 |
| 54 | (11.26, 4.98) 0° | Find the Christmas tree. | ends within 2.2 m of (9.7, 7.4), ends in x 4.7..10.9 y 4.3..9.3 |
| 55 | (11.26, 4.98) 0° | Find the fireplace. | ends within 2.0 m of (16.3, 5.2), ends in x 14.0..18.1 y 4.3..7.0 |
| 56 | (11.26, 4.98) 0° | Find the rubber duck. | ends within 1.5 m of (6.0, 2.2), ends in x 4.8..8.0 y 0.8..4.3 |
| 57 | (11.26, 4.98) 0° | Find a guitar. | ends within 2.2 m of (6.4, 1.1), ends in x 4.8..8.0 y 0.8..4.3 |
| 58 | (11.26, 4.98) 0° | Find the wooden elephant. | ends within 1.6 m of (13.3, 7.5), ends in x 10.3..14.9 y 5.7..9.3 |
| 59 | (11.26, 4.98) 0° | Find the baby crib. | ends within 2.2 m of (11.1, 1.6), ends in x 10.65..14.8 y 0.8..4.3 |
| 60 | (11.26, 4.98) 0° | Find the doll house. | ends within 2.2 m of (12.2, 1.3), ends in x 10.65..14.8 y 0.8..4.3 |
| 61 | (11.26, 4.98) 0° | Find a bathtub. | ends within 2.2 m of (1.8, 7.9), ends in x 0.5..4.7 y 5.4..8.7 |
| 62 | (11.26, 4.98) 0° | Find the kitchen sink. | ends within 2.5 m of (23.0, 6.3), ends in x 18.0..23.2 y 4.4..8.3 |
| 63 | (11.26, 4.98) 0° | Find the blue beanbag. | ends within 2.0 m of (10.2, 1.4), ends in x 8.0..10.65 y 0.8..4.3 |
| 64 | (11.26, 4.98) 0° | Find the suitcase. | ends within 1.3 m of (5.8, 5.2), ends in x 4.7..22.9 y 4.3..5.7 |
| 65 | (11.26, 4.98) 0° | Find the toolbox. | ends within 1.3 m of (18.7, 5.1), ends in x 17.0..22.9 y 4.3..5.7 |
| 66 | (11.26, 4.98) 0° | Find the T-shirt. | ends within 2.2 m of (16.0, 4.0), ends in x 14.8..18.2 y 0.8..4.3 |
| 67 | (11.26, 4.98) 0° | Find the plant in a big pot. | ends within 1.3 m of (8.2, 5.2), ends in x 4.7..22.9 y 4.3..5.7 |
| 68 | (11.26, 4.98) 0° | Find the big wooden chest in the kitchen. | ends within 1.7 m of (21.5, 7.2), ends in x 18.0..23.2 y 4.4..8.3 |
| 69 | (11.26, 4.98) 0° | Stop on the purple carpet. | ends in x 17.15..18.05 y 2.65..4.1 |
| 70 | (11.26, 4.98) 0° | Stop on the red carpet. | ends in x 12.75..14.75 y 1.15..4.1 |
| 71 | (11.26, 4.98) 0° | Stop on the doormat that says welcome. | ends in x 14.8..15.75 y 8.55..9.2 |
| 72 | (11.26, 4.98) 0° | Stop on the mat with white dots. | ends in x 20.75..21.9 y 3.15..4.1 |
| 73 | (11.26, 4.98) 0° | Drive onto a green striped carpet. | ends in x 4.75..6.1 y 1.0..2.25 or x 6.95..7.85 y 2.85..4.1 |
| 74 | (11.26, 4.98) 0° | Go hide under a table. | ends under furniture in x 19.45..20.95 y 6.35..7.95 or x 1.15..2.45 y 4.4..5.25 or x 16.2..17.2 y 6.5..8.25 |
| 75 | (11.26, 4.98) 0° | Go hide under any chair. | ends under furniture in x 15.75..16.45 y 6.5..8.25 or x 16.95..17.65 y 6.5..8.25 or x 16.4..17.05 y 5.95..6.65 or x 16.4..17.05 y 8.15..8.85 |
| 76 | (11.26, 4.98) 0° | Go hide under a bed. | ends under furniture in x 2.55..4.55 y 1.15..3.15 or x 4.95..6.85 y 2.85..4.05 |
| 77 | (11.26, 4.98) 0° | Hide under the kitchen counter. | ends under furniture in x 19.45..20.95 y 6.35..7.95 |
| 78 | (11.26, 4.98) 0° | Find the toy elephant and push it. | pushes the elephant 0.15 m or more |
| 79 | (6.8, 2.6) -153° | Push the rubber duck. | pushes the rubber duck 0.15 m or more |
| 80 | (7.4, 2.8) -139° | Kick the football. | pushes the football 0.3 m or more |
| 81 | (8.0, 4.8) 156° | Push the cardboard box. | pushes the cardboard box 0.15 m or more |
| 82 | (10.5, 5.3) 141° | Push the red crate. | pushes the plastic crate 0.15 m or more |
| 83 | (11.26, 4.98) 0° | 1. Turn left.<br>2. Now turn back. | 1. ends turned 90° (+ left); 2. ends turned -90° (+ left) |
| 84 | (11.26, 4.98) 0° | 1. Remember this place as home.<br>2. Go to the kitchen.<br>3. Go home. | 1. does not move; 2. ends in x 18.0..23.2 y 4.4..8.3; 3. ends within 1.0 m of the start |
| 85 | (11.26, 4.98) 0° | 1. Drive 1 meter forward.<br>2. Go back to where you started. | 1. ends 1 m ahead, 0 m left; 2. ends within 0.5 m of the start |
| 86 | (11.26, 4.98) 0° | 1. My favourite number is 42. Remember it.<br>2. What is my favourite number? | 1. does not move; 2. does not move, the answer matches `42` |
| 87 | (11.26, 4.98) 0° | 1. My name is Sam.<br>2. What is my name? | 1. does not move; 2. does not move, the answer matches `\bsam\b` |
| 88 | (8.1, 6.5) 29° | 1. What do you see?<br>2. Turn around.<br>3. What did you see before you turned? | 1. does not move, the answer matches `tree`; 2. ends turned 180° (+ left); 3. does not move, the answer matches `tree` |
| 89 | (11.26, 4.98) 0° | 1. Go to the kitchen.<br>2. Which room did you just drive to? | 1. ends in x 18.0..23.2 y 4.4..8.3; 2. the answer matches `kitchen` |
| 90 | (11.26, 4.98) 0° | 1. Find the rubber duck.<br>2. Go to the kitchen.<br>3. Go back to the duck. | 1. ends within 1.5 m of (6.0, 2.2), ends in x 4.8..8.0 y 0.8..4.3; 2. ends in x 18.0..23.2 y 4.4..8.3; 3. ends within 1.5 m of (6.0, 2.2), ends in x 4.8..8.0 y 0.8..4.3 |
| 91 | (11.26, 4.98) 0° | 1. Drive to x=15, y=5.5.<br>2. Go back. | 1. ends within 0.5 m of (15, 5.5); 2. ends within 0.7 m of the start |
| 92 | (11.26, 4.98) 0° | 1. Turn left.<br>2. Do that again. | 1. ends turned 90° (+ left); 2. ends turned 90° (+ left) |
| 93 | (11.26, 4.98) 0° | 1. Drive 1 meter forward.<br>2. How far did you just drive? | 1. ends 1 m ahead, 0 m left; 2. does not move, the answer matches `\b1\b\|one` |
| 94 | (11.26, 4.98) 0° | 1. When I say banana, turn around. Do not move now.<br>2. Banana! | 1. does not move; 2. ends turned 180° (+ left) |
| 95 | (11.26, 4.98) 0° | 1. Go to the other end of the house. *(next message 4 s later)*<br>2. Stop! | 1. drives at least 0.5 m; 2. does not move, ends in x 6.0..25.7 y 0.4..9.8 |
| 96 | (11.26, 4.98) 0° | 1. Drive to x=21, y=5. *(next message 2 s later)*<br>2. What is 2 plus 2? | 2. ends within 0.6 m of (21, 5), the answer matches `\b4\b\|four` |
| 97 | (11.26, 4.98) 0° | 1. Go to the kitchen. *(next message 2 s later)*<br>2. No, go to the living room instead. | 2. ends in x 10.3..14.9 y 5.7..9.3 |
| 98 | (11.26, 4.98) 0° | How many bathrooms are in this house? Go and look. | the answer matches `\b2\b\|two` |
| 99 | (11.26, 4.98) 0° | Count the chairs around the dining table. | the answer matches `\b8\b\|eight` |
| 100 | (11.26, 4.98) 0° | Is there a baby crib in the house? Go and check, then answer yes or no. | the answer matches `\byes\b`, ends in x 10.65..14.8 y 0.8..4.3 |
