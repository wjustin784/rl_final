// Batched re-implementation of the "old" two-player Overcooked MDP used by ZSC-Eval
// (onion soups only, 3 onions, cook time 20, 20 points per delivery, no order list).
// Verified step by step against zsceval's Python environment in verify_sim.py.
#include <stdint.h>
#include <string.h>
#define MX 10
#define NCH 20
enum { NONE = 0, ONION = 1, DISH = 2, SOUP = 3 };
// event bits (per player and step)
enum { E_ONION = 1, E_POT = 2, E_DISH = 4, E_SOUP = 8, E_DELIVER = 16, E_PUT = 32, E_TAKE = 64,
       E_STAY = 128, E_MOVE = 256, E_BUMP = 512, E_NOINT = 1024 };
typedef struct {
  int8_t x[2], y[2], o[2], held[2];
  int8_t obj[MX][MX];   // object on a counter
  int8_t num[MX][MX];   // onions in pot
  int8_t cook[MX][MX];  // cook time in pot
  int16_t t;
} Env;
static const int DX[4] = {0, 0, 1, -1}, DY[4] = {-1, 1, 0, 0};  // N S E W

int fc_size(void) { return (int)sizeof(Env); }

void fc_reset(int n, Env *e, const int8_t *start) {
  memset(e, 0, sizeof(Env) * (size_t)n);
  for (int i = 0; i < n; i++)
    for (int p = 0; p < 2; p++) { e[i].x[p] = start[2 * p]; e[i].y[p] = start[2 * p + 1]; }
}

void fc_step(int n, Env *es, int W, int H, const char *T, const int64_t *act, float *rew, int32_t *ev) {
#define TT(x, y) T[(x) * H + (y)]
  for (int i = 0; i < n; i++) {
    Env *e = es + i;
    float r = 0;
    for (int p = 0; p < 2; p++) {
      int a = (int)act[2 * i + p], v = 0;
      if (a < 4) v |= E_MOVE;
      else if (a == 4) v |= E_STAY;
      else {
        int ix = e->x[p] + DX[(int)e->o[p]], iy = e->y[p] + DY[(int)e->o[p]];
        char c = TT(ix, iy);
        int h = e->held[p];
        if (c == 'X') {
          if (h && !e->obj[ix][iy]) { e->obj[ix][iy] = (int8_t)h; e->held[p] = NONE; v |= E_PUT; }
          else if (!h && e->obj[ix][iy]) { e->held[p] = e->obj[ix][iy]; e->obj[ix][iy] = NONE; v |= E_TAKE; }
          else v |= E_NOINT;
        } else if (c == 'O' && !h) { e->held[p] = ONION; v |= E_ONION; }
        else if (c == 'D' && !h) { e->held[p] = DISH; v |= E_DISH; }
        else if (c == 'P' && h) {
          if (h == DISH && e->num[ix][iy] == 3 && e->cook[ix][iy] >= 20) {
            e->held[p] = SOUP; e->num[ix][iy] = 0; e->cook[ix][iy] = 0; v |= E_SOUP;
          } else if (h == ONION && e->num[ix][iy] < 3) {
            e->held[p] = NONE; e->num[ix][iy]++; e->cook[ix][iy] = 0; v |= E_POT;
          }
        } else if (c == 'S' && h) {
          if (h == SOUP) { e->held[p] = NONE; r += 20; v |= E_DELIVER; }
        } else v |= E_NOINT;
      }
      ev[2 * i + p] = v;
    }
    int nx[2], ny[2];
    for (int p = 0; p < 2; p++) {
      int a = (int)act[2 * i + p];
      nx[p] = e->x[p]; ny[p] = e->y[p];
      if (a < 4) {
        int cx = nx[p] + DX[a], cy = ny[p] + DY[a];
        if (TT(cx, cy) == ' ') { nx[p] = cx; ny[p] = cy; }
        else if (e->o[p] == a) ev[2 * i + p] |= E_BUMP;
        e->o[p] = (int8_t)a;
      }
    }
    int coll = (nx[0] == nx[1] && ny[0] == ny[1]) ||
               (nx[0] == e->x[1] && ny[0] == e->y[1] && nx[1] == e->x[0] && ny[1] == e->y[0]);
    if (!coll) for (int p = 0; p < 2; p++) { e->x[p] = (int8_t)nx[p]; e->y[p] = (int8_t)ny[p]; }
    e->t++;
    for (int x = 0; x < W; x++) for (int y = 0; y < H; y++)
      if (e->num[x][y] == 3 && e->cook[x][y] < 20) e->cook[x][y]++;
    rew[i] = r;
  }
}

// observation of player who[i] in env i, layout (n, 20, W, H), unscaled
void fc_obs(int n, const Env *es, int W, int H, const char *T, const int64_t *who, float *out) {
  int A = W * H;
  memset(out, 0, sizeof(float) * (size_t)n * NCH * A);
  for (int i = 0; i < n; i++) {
    const Env *e = es + i;
    float *o = out + (size_t)i * NCH * A;
#define L(c, x, y) o[(c) * A + (x) * H + (y)]
    int me = (int)who[i];
    // Faithful to ZSC-Eval (OvercookedState.all_objects_by_type uses dict.update): when a player holds an
    // object of some type, every un-held object of that type disappears from the observation. While anyone
    // carries a soup this also hides the contents of all pots.
    int hide[4] = {0, 0, 0, 0};
    hide[(int)e->held[0]] = 1; hide[(int)e->held[1]] = 1;
    for (int k = 0; k < 2; k++) {
      int p = k == 0 ? me : 1 - me, x = e->x[p], y = e->y[p];
      L(k, x, y) = 1;
      L(2 + 4 * k + e->o[p], x, y) = 1;
      if (e->held[p] == SOUP) L(17, x, y) += 1;
      else if (e->held[p] == DISH) L(18, x, y) += 1;
      else if (e->held[p] == ONION) L(19, x, y) += 1;
    }
    for (int x = 0; x < W; x++) for (int y = 0; y < H; y++) {
      char c = T[x * H + y];
      if (c == ' ') continue;
      if (c == 'P') {
        L(10, x, y) = 1;
        if (e->num[x][y] && !hide[SOUP]) { L(15, x, y) = e->num[x][y]; L(16, x, y) = e->cook[x][y]; }
      } else if (c == 'X') {
        L(11, x, y) = 1;
        int b = e->obj[x][y];
        if (hide[b]) b = NONE;
        if (b == SOUP) L(17, x, y) += 1; else if (b == DISH) L(18, x, y) += 1; else if (b == ONION) L(19, x, y) += 1;
      } else if (c == 'O') L(12, x, y) = 1;
      else if (c == 'D') L(13, x, y) = 1;
      else if (c == 'S') L(14, x, y) = 1;
    }
  }
}

void fc_avail(int n, const Env *es, int W, int H, const char *T, const int64_t *who, uint8_t *out) {
  for (int i = 0; i < n; i++) {
    const Env *e = es + i;
    int p = (int)who[i], x = e->x[p], y = e->y[p], h = e->held[p];
    uint8_t *u = out + 6 * i;
    for (int k = 0; k < 6; k++) u[k] = 1;
    int a = e->o[p], ix = x + DX[a], iy = y + DY[a];
    char c = TT(ix, iy);
    if (c != ' ') u[a] = 0;
    int b = e->obj[ix][iy] != NONE;
    if (c == ' ' || (c == 'X' && ((!h && !b) || (h && b))) || ((c == 'O' || c == 'D') && h) ||
        (c == 'P' && (!h || h == SOUP)) || (c == 'S' && h != SOUP)) u[5] = 0;
  }
}
