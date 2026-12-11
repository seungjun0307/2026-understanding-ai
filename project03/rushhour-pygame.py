# ------------------------ FILL HERE ----------------------------------
from simpleai.search import astar as simpleai_astar, SearchProblem


def astar(problem):
    # 이미 탐색한 보드의 중복 확장을 줄인다.
    return simpleai_astar(problem, graph_search=True)


class RushHour(SearchProblem):
    BOARD_SIZE = 6
    EXIT_ROW = 2
    EMPTY = 'o'
    RED_CAR = 'A'

    def __init__(self, initial_state):
        self.initial_state = initial_state

    def find_car_positions(self, state):
        """자동차별 (행, 열) 좌표를 저장한다."""
        car_positions = {car: [] for car in state if car != self.EMPTY}
        for index, car in enumerate(state):
            if car != self.EMPTY:
                row = index // self.BOARD_SIZE
                col = index % self.BOARD_SIZE
                car_positions[car].append((row, col))
        return car_positions

    def actions(self, state):
        """충돌하지 않고 이동할 수 있는 모든 행동을 찾는다."""
        possible_actions = []
        size = self.BOARD_SIZE
        car_positions = self.find_car_positions(state)
        trucks = [car for car in car_positions if len(car_positions[car]) == 3]
        cars = [car for car in car_positions if len(car_positions[car]) != 3]
        for car in trucks + cars:
            positions = car_positions[car]
            first_row, first_col = positions[0]
            last_row, last_col = positions[-1]
            # 가로 차량은 행, 세로 차량은 열을 하나의 이동 줄로 본다.
            if first_row == last_row:
                line = state[first_row * size:(first_row + 1) * size]
                first, last = first_col, last_col
            else:
                line = [state[row * size + first_col] for row in range(size)]
                first, last = first_row, last_row

            # 왼쪽 또는 위쪽 이동
            for distance in range(1, first + 1):
                if line[first - distance] != self.EMPTY:
                    break
                possible_actions.append((car, -distance))
            # 오른쪽 또는 아래쪽 이동
            for distance in range(1, size - last):
                if line[last + distance] != self.EMPTY:
                    break
                possible_actions.append((car, distance))
        return possible_actions

    def result(self, state, action):
        """합법적인 행동을 적용한 새 보드를 반환한다."""
        car, distance = action
        size = self.BOARD_SIZE
        cells = [index for index in range(len(state)) if state[index] == car]
        # 가로 차량은 한 칸당 인덱스 1, 세로 차량은 size만큼 이동한다.
        step = 1 if cells[0] // size == cells[-1] // size else size
        new_state = list(state)
        for index in cells:
            new_state[index] = self.EMPTY
        for index in cells:
            new_state[index + distance * step] = car
        return ''.join(new_state)

    def is_goal(self, state):
        exit_index = (self.EXIT_ROW + 1) * self.BOARD_SIZE - 1
        return state[exit_index] == self.RED_CAR

    def find_indirect_blocker_options(self, state, positions, required_cars):
        """출구 행을 벗어나기 위해 비워야 하는 차량을 방향별로 찾는다."""
        top, col = positions[0]
        bottom = positions[-1][0]
        length = len(positions)
        exit_row = self.EXIT_ROW
        size = self.BOARD_SIZE
        if top == bottom:
            return []

        # 해당 차량이 있는 세로줄만 꺼낸다.
        column = [state[row * size + col] for row in range(size)]
        paths = []
        if exit_row - length >= 0:
            paths.append(column[exit_row - length:top])
        if exit_row + length < size:
            paths.append(column[bottom + 1:exit_row + length + 1])
        # 빈칸과 이미 계산한 차량은 제외한다.
        excluded = required_cars | {self.EMPTY}
        return [set(path) - excluded for path in paths]

    def heuristic(self, state):
        """목표 차량 + 직접 장애 차량 + 최소 간접 장애 차량 수."""
        if self.is_goal(state):
            return 0
        red_right = state.rindex(self.RED_CAR)
        exit_end = (self.EXIT_ROW + 1) * self.BOARD_SIZE
        direct_blockers = set(state[red_right + 1:exit_end]) - {self.EMPTY}
        base_cost = 1 + len(direct_blockers)
        if not direct_blockers:
            return base_cost
        required_cars = direct_blockers | {self.RED_CAR}
        car_positions = self.find_car_positions(state)

        # 각 방향에서 필요한 차량을 합치고 중복을 제거한다.
        blocker_combinations = [set()]
        for car in direct_blockers:
            options = self.find_indirect_blocker_options(state, car_positions[car], required_cars)
            if not options:
                return base_cost
            if set() in options:
                continue  # 추가 차량 없이 빠질 수 있는 방향이 있다.
            blocker_combinations = [previous | option for previous in blocker_combinations
                                    for option in options]
        # 추가 차량이 가장 적은 조합을 선택한다.
        min_extra = min([len(cars) for cars in blocker_combinations])
        return base_cost + min_extra
# ---------------------------------------------------------------------



import pygame, sys
pygame.init()

import numpy as np

# global variables (should be multiples of 6)
WIDTH, HEIGHT = 540, 540
MESSAGE_MARGIN = 40
red = (180, 10, 0)
blue = (0, 20, 245)
yellow = (255, 227, 56)
green = (0, 128, 0)
gray = (105, 105, 105)
purple = (160, 32, 240)
brown = (165,42,42)
scarlet = (17, 169,1)
white = (255, 255, 255)
black = (0, 0, 0)
boardcolor = [white, black]
playercolor = [ None, red, blue, yellow, green ] # border color of selected cells
font = pygame.font.SysFont("comicsans",18)
linecolor = white
prime_car = red
second_car = blue

# create window
screen = pygame.display.set_mode((WIDTH, HEIGHT+MESSAGE_MARGIN*3))
pygame.display.set_caption("RUSH HOUR")

state_input = "EBBCCCEooFGHAAoFGHooooGIoooooIoooDDI"

#with open("rush12.txt", "r") as f:
#    with open("rush12nox.txt", "w") as o:
#        lines = f.readlines()
#        for line in lines:
#            if 'x' not in line:
#                o.write(line)

import random
with open("rush10nox.txt", "r") as f:
    lines = f.readlines()
    min_move, state_input, _ = random.choice(lines).split()
    min_move = int(min_move)
    print("min move: {}, board: {}".format(min_move, state_input))


# game state
# 0: empty
# 1/2: red/blue of player 1
# 3/4: yellow/green of player 2
state = np.array([
    [  0,  0,  0,  0,  0,  0  ],
    [  0,  0,  0,  0,  0,  0  ],
    [  0,  0,  0,  0,  0,  0  ],
    [  0,  0,  0,  0,  0,  0  ],
    [  0,  0,  0,  0,  0,  0  ],
    [  0,  0,  0,  0,  0,  0  ],
], dtype=np.int16)

car_alphabet = [ 'o', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R' ]
car_idx      = { c:idx for idx, c in enumerate(car_alphabet) }
car_info     = {} # dictionary of car_num:{"cells":list of cell positions, "direction":tuple, "len":int }
red_car      = 1
selected_car = None

# winner at game over
winner = None
is_gameover = False
move_cnt = 0

# create a surface object, image is drawn on it.
CELL_WIDTH, CELL_HEIGHT = WIDTH/6, HEIGHT/6
hint_action = None
button_rect = None  # 버튼 영역을 저장할 변

def _button(txt, backgr, butcol, textcol):
    # button background
    rect = pygame.Rect( (0, HEIGHT), (WIDTH, MESSAGE_MARGIN) )
    pygame.draw.rect(screen, backgr, rect)
    # draw a rect button
    rect = pygame.Rect( (0 + 4, HEIGHT + 4), (WIDTH-8, MESSAGE_MARGIN-8))
    pygame.draw.rect(screen, butcol, rect, border_radius=8)
    # button message
    pos_text = font.render(txt, True, textcol)
    pos_rect = pos_text.get_rect()
    pos_rect.center = ( WIDTH/2, HEIGHT + MESSAGE_MARGIN/2 )
    screen.blit(pos_text, pos_rect)
    # 버튼 영역 반환
    button_rect = pygame.Rect( (0 + 4, HEIGHT + 4), (WIDTH - 8, MESSAGE_MARGIN - 8))
    return button_rect

def _message_margin(txt, backgr, textcol, y_offset=None):
    if y_offset is None:
        y_offset = HEIGHT + MESSAGE_MARGIN
    rect = pygame.Rect( (0, y_offset), (WIDTH, MESSAGE_MARGIN) )
    pygame.draw.rect(screen, backgr, rect)
    pos_text = font.render(txt, True, textcol)
    pos_rect = pos_text.get_rect()
    pos_rect.center = ( WIDTH/2, y_offset + MESSAGE_MARGIN/2 )
    screen.blit(pos_text, pos_rect)

def show_msg():
    global button_rect
    txt = "Show me the solution"
    button_rect = _button(txt, black, white, black)

    if is_gameover:
        txt = "Game over ({} moves / min move = {})".format(move_cnt, min_move)
    else:
        txt = "# of moves = {} (min move = {})".format(move_cnt, min_move)
    _message_margin(txt, black, white, y_offset=HEIGHT + MESSAGE_MARGIN)

    if hint_action is not None:
        car_char, delta = hint_action
        txt = f"Hint: Move car {car_char} by {delta} step(s)"
        _message_margin(txt, black, white, y_offset=HEIGHT + MESSAGE_MARGIN * 2)

def decode_board(code: str):
    state = np.zeros(shape=(6, 6), dtype=np.int16)
    car_info = dict()

    # translate the code string to 6x6 board
    for idx, c in enumerate(code):
        state[(idx // 6), (idx % 6)] = car_idx[c]
        if car_idx[c] > 0:
            if car_idx[c] in car_info.keys():
                car_info[car_idx[c]]["cells"].append(np.array(((idx // 6), (idx % 6)), dtype=np.int64))
            else:
                car_info[car_idx[c]] = dict()
                car_info[car_idx[c]]["cells"] = [ np.array(((idx // 6), (idx % 6)), dtype=np.int64) ]
    # compute the direction of cars ((1, 0): vertical, (0, 1): horizontal)
    # and their length
    for c, info in car_info.items():
        delta = np.array(info["cells"][1], dtype=np.int64) - np.array(info["cells"][0], dtype=np.int64)
        info["len"] = len(info["cells"])
        info["direction"] = delta
    
    return state, car_info

def encode_board(_state):
    ret = ''
    for i in range(6):
        for j in range(6):
            ret += car_alphabet[_state[i][j]]
    return ret

def draw_board(surf):
    # black background
    rect = pygame.Rect((0, 0), (WIDTH, HEIGHT))
    pygame.draw.rect(surf, black, rect)

    for i in range(6):
        for j in range(6):
            rect = pygame.Rect(
                (j * CELL_WIDTH, i * CELL_HEIGHT), (CELL_WIDTH, CELL_HEIGHT))
            pygame.draw.rect(surf, gray, rect, width=1)

    for c, info in car_info.items():
        # 빈 셀인지 체크
        if c > 0:
            col = prime_car if c == 1 else second_car
            # 힌트 차라면 다른 색으로 표시
            if hint_action is not None and c == car_idx[hint_action[0]]:
                col = purple
            # vertical
            if info["direction"][0] == 1:
                rect = pygame.Rect(
                        (info["cells"][0][1] * CELL_WIDTH + 5, info["cells"][0][0] * CELL_HEIGHT + 5), 
                        (CELL_WIDTH - 10, CELL_HEIGHT * info["len"] - 10))
                pygame.draw.rect(surf, col, rect, border_radius=8)
            # horizontal
            else:
                rect = pygame.Rect(
                        (info["cells"][0][1] * CELL_WIDTH + 5, info["cells"][0][0] * CELL_HEIGHT + 5), 
                        (CELL_WIDTH * info["len"] - 10, CELL_HEIGHT - 10))
                pygame.draw.rect(surf, col, rect, border_radius=8)
    
    if selected_car is not None:
        # vertical
        if car_info[selected_car]["direction"][0] == 1:
            rect = pygame.Rect(
                    (car_info[selected_car]["cells"][0][1] * CELL_WIDTH, car_info[selected_car]["cells"][0][0] * CELL_HEIGHT), 
                    (CELL_WIDTH, CELL_HEIGHT * car_info[selected_car]["len"]))
            pygame.draw.rect(surf, yellow, rect, width=3)
        # horizontal
        else:
            rect = pygame.Rect(
                    (car_info[selected_car]["cells"][0][1] * CELL_WIDTH, car_info[selected_car]["cells"][0][0] * CELL_HEIGHT), 
                    (CELL_WIDTH * car_info[selected_car]["len"], CELL_HEIGHT))
            pygame.draw.rect(surf, yellow, rect, width=3)

# given the selected car and clicked target cell,
# move the car
# return false if it is an invalid move
def make_move(selected_car: int, cell_pos: tuple):
    global state, car_info, move_cnt

    if state[tuple(cell_pos)] > 0:
        return False
    
    tar_pos = np.array(cell_pos, dtype=np.int64)
    car_pos, direction, car_len = car_info[selected_car]["cells"][0], \
                                  car_info[selected_car]["direction"], \
                                  car_info[selected_car]["len"]
    delta = tar_pos - car_pos

    # if tar_pos is not aligned with the car (horizontally or vertically)
    if delta[0] != 0 and delta[1] != 0:
        return False
    if delta[0] != 0 and direction[0] == 0:
        return False
    if delta[1] != 0 and direction[1] == 0:
        return False
    
    # if vertically downward,
    if delta[0] > 0:
        for i in range(car_len, delta[0]+1):
            if state[tuple(car_pos + i * direction)] > 0:
                return False
        for car_cell in car_info[selected_car]['cells']:
            state[tuple(car_cell)] = 0
        for car_cell in car_info[selected_car]['cells']:
            car_cell += direction * (delta[0] - car_len + 1)
            state[tuple(car_cell)] = selected_car
    # if vertically upward
    elif delta[0] < 0:
        for i in range(-1, delta[0]-1, -1):
            if state[tuple(car_pos + i * direction)] > 0:
                return False
        for car_cell in car_info[selected_car]['cells']:
            state[tuple(car_cell)] = 0
        for car_cell in car_info[selected_car]['cells']:
            car_cell += direction * delta[0]
            state[tuple(car_cell)] = selected_car
    # if horizontally rightward
    elif delta[1] > 0:
        for i in range(car_len, delta[1]+1):
            if state[tuple(car_pos + i * direction)] > 0:
                return False
        for car_cell in car_info[selected_car]['cells']:
            state[tuple(car_cell)] = 0
        for car_cell in car_info[selected_car]['cells']:
            car_cell += direction * (delta[1] - car_len + 1)
            state[tuple(car_cell)] = selected_car
    # if horizontally leftward
    elif delta[1] < 0:
        for i in range(-1, delta[1]-1, -1):
            if state[tuple(car_pos + i * direction)] > 0:
                return False
        for car_cell in car_info[selected_car]['cells']:
            state[tuple(car_cell)] = 0
        for car_cell in car_info[selected_car]['cells']:
            car_cell += direction * delta[1]
            state[tuple(car_cell)] = selected_car
    move_cnt += 1
    return True


def cell_coord(pos: tuple):
    # get row and col & return
    # note that y -> row number, x -> col number
    return (int(pos[1] / CELL_HEIGHT), int(pos[0] / CELL_WIDTH))

# game over if there is a 3 combo and each piece cannot be flipped anymore
def game_over():
    # last cell of red car is on the rightmost column of the board
    if car_info[red_car]['cells'][car_info[red_car]['len']-1][1] == 5:
        return True
    return False

state, car_info = decode_board(state_input)

running = True
while running:
    pygame.time.delay(100)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
            break
        elif event.type == pygame.MOUSEBUTTONDOWN:
            pos = pygame.mouse.get_pos()
            if button_rect is not None and button_rect.collidepoint(pos):
                # 버튼이 클릭되었을 때
                current_state_str = encode_board(state)
                problem = RushHour(current_state_str)
                result = astar(problem)
                solution_actions = result.path()
                if len(solution_actions) > 1:
                    next_action = solution_actions[1][0]
                    hint_action = next_action
                else:
                    hint_action = None
            elif not is_gameover:
                if selected_car is None:
                    # calculate the clicked piece
                    cell_pos = cell_coord(pygame.mouse.get_pos())

                    # clicked out of board such as message box
                    if (cell_pos[0] <  0 or cell_pos[0] >= 6) or (cell_pos[1] < 0 or cell_pos[1] >= 6):
                        continue
                    selected_car = state[cell_pos] if state[cell_pos] != 0 else None
                    # 힌트 액션이 있고, 플레이어가 움직였다면 힌트 초기화
                    if hint_action is not None:
                        hint_action = None
                break
        elif event.type == pygame.MOUSEBUTTONUP and not is_gameover:
            if selected_car is not None:
                 # calculate the clicked piece
                cell_pos = cell_coord(pygame.mouse.get_pos())

                # clicked out of board such as message box
                if (cell_pos[0] <  0 or cell_pos[0] >= 6) or (cell_pos[1] < 0 or cell_pos[1] >= 6):
                    continue
                
                if make_move(selected_car, cell_pos):
                    if game_over():
                        is_gameover = True
                selected_car = None
                # 힌트 액션이 있고, 플레이어가 움직였다면 힌트 초기화
                if hint_action is not None:
                    hint_action = None
                break

    draw_board(screen)
    show_msg()
    pygame.display.update()


pygame.quit()
sys.exit()
