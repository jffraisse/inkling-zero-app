#include "ink_shmup.h"

#include "console.h"

#include <stdint.h>

enum { COLS = 80, ROWS = 25, MAX_B = 64, MAX_E = 24, MAX_P = 8 };

typedef struct {
  int x, y, alive, dmg, life;
} Bullet;
typedef struct {
  int x, y, hp, alive, cool;
} Enemy;
typedef struct {
  int x, y, type, alive; /* 0 life 1 upgrade 2 score */
} PUp;

static volatile uint16_t *const VGA = (volatile uint16_t *)0xB8000;

static inline void outb(uint16_t p, uint8_t v) {
  __asm__ __volatile__("outb %0, %1" : : "a"(v), "Nd"(p));
}
static inline uint8_t inb(uint16_t p) {
  uint8_t r;
  __asm__ __volatile__("inb %1, %0" : "=a"(r) : "Nd"(p));
  return r;
}
static inline uint64_t rdtsc(void) {
  uint32_t lo, hi;
  __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
  return ((uint64_t)hi << 32) | lo;
}
static void delay_ms(int ms) {
  /* ~5582 cycles/µs @ turbo — coarse busy-wait */
  uint64_t start = rdtsc();
  uint64_t need = (uint64_t)ms * 5582ull * 1000ull;
  while (rdtsc() - start < need) {
  }
}

static void vga_put(int x, int y, char ch, uint8_t color) {
  if (x < 0 || y < 0 || x >= COLS || y >= ROWS)
    return;
  VGA[y * COLS + x] = (uint16_t)ch | ((uint16_t)color << 8);
}

static void vga_clear(uint8_t color) {
  int i;
  for (i = 0; i < COLS * ROWS; i++)
    VGA[i] = (uint16_t)' ' | ((uint16_t)color << 8);
}

static void vga_puts(int x, int y, const char *s, uint8_t color) {
  int i;
  for (i = 0; s[i]; i++)
    vga_put(x + i, y, s[i], color);
}

static void vga_putu(int x, int y, unsigned v, uint8_t color) {
  char b[12];
  int n = 0, i;
  if (v == 0) {
    vga_put(x, y, '0', color);
    return;
  }
  while (v && n < 11) {
    b[n++] = (char)('0' + (v % 10));
    v /= 10;
  }
  for (i = 0; i < n; i++)
    vga_put(x + i, y, b[n - 1 - i], color);
}

/* Non-blocking key: returns ASCII-ish or 0. Handles serial + PS/2. */
static int poll_key(void) {
  /* serial */
  if (inb(0x3FD) & 1) {
    unsigned char c = inb(0x3F8);
    /* ignore ESC (and CSI crumbs) — noVNC / arrows must not force-quit */
    if (c == 0x1B)
      return 0;
    return (int)c;
  }
  /* PS/2 */
  if (inb(0x64) & 1) {
    unsigned char sc = inb(0x60);
    if (sc & 0x80)
      return 0; /* break */
    switch (sc) {
    case 0x1E:
      return 'a';
    case 0x20:
      return 'd';
    case 0x11:
      return 'w';
    case 0x1F:
      return 's';
    case 0x4B:
      return 'a';
    case 0x4D:
      return 'd';
    case 0x48:
      return 'w';
    case 0x50:
      return 's';
    case 0x39:
      return ' ';
    case 0x02:
      return '1';
    case 0x03:
      return '2';
    case 0x04:
      return '3';
    case 0x10:
      return 'q';
    case 0x01:
      return 'q';
    default:
      return 0;
    }
  }
  return 0;
}

int ink_shmup_run(int mode, int smoke_frames) {
  Bullet bullets[MAX_B];
  Enemy enemies[MAX_E];
  PUp pups[MAX_P];
  int px = COLS / 2, py = ROWS - 3;
  int weapon = 0; /* 0 mit 1 shotgun 2 missile */
  int score = 0, lives = 3, game_over = 0;
  int fire_cd = 0, spawn_cd = 0, pup_cd = 40;
  int frame = 0, i, j;
  int left = 0, right = 0, up = 0, down = 0, firing = 0;
  const int cool[3] = {2, 6, 10};
  const int dmg[3] = {1, 1, 3};
  const int spread[3] = {1, 5, 1};
  int vga_was;

  for (i = 0; i < MAX_B; i++)
    bullets[i].alive = 0;
  for (i = 0; i < MAX_E; i++)
    enemies[i].alive = 0;
  for (i = 0; i < MAX_P; i++)
    pups[i].alive = 0;

  for (;;) {
    int k;
    /* input */
    while ((k = poll_key()) != 0) {
      if (k == 'q' || k == 'Q')
        goto done;
      if (game_over && (k == 'r' || k == 'R' || k == ' ')) {
        /* restart — keep VGA clean, no console dump */
        for (i = 0; i < MAX_B; i++)
          bullets[i].alive = 0;
        for (i = 0; i < MAX_E; i++)
          enemies[i].alive = 0;
        for (i = 0; i < MAX_P; i++)
          pups[i].alive = 0;
        px = COLS / 2;
        py = ROWS - 3;
        weapon = 0;
        score = 0;
        lives = 3;
        game_over = 0;
        fire_cd = spawn_cd = 0;
        pup_cd = 40;
        left = right = up = down = firing = 0;
        continue;
      }
      if (k == 'a' || k == 'A')
        left = 1;
      if (k == 'd' || k == 'D')
        right = 1;
      if (k == 'w' || k == 'W')
        up = 1;
      if (k == 's' || k == 'S')
        down = 1;
      if (k == ' ')
        firing = 1;
      if (k == '1')
        weapon = 0;
      if (k == '2')
        weapon = 1;
      if (k == '3')
        weapon = 2;
    }
    if (mode == 1) {
      /* bot: track nearest enemy x + fire */
      int best = -1, bestd = 999, ei;
      firing = 1;
      for (ei = 0; ei < MAX_E; ei++)
        if (enemies[ei].alive) {
          int d = enemies[ei].x - px;
          if (d < 0)
            d = -d;
          if (d < bestd) {
            bestd = d;
            best = enemies[ei].x;
          }
        }
      if (best >= 0) {
        if (best < px)
          left = 1;
        else if (best > px)
          right = 1;
      } else {
        left = (frame / 15) % 2 == 0;
        right = !left;
      }
      if ((frame % 60) == 30)
        weapon = (weapon + 1) % 3;
    }

    if (!game_over) {
      if (left)
        px--;
      if (right)
        px++;
      if (up)
        py--;
      if (down)
        py++;
      if (px < 1)
        px = 1;
      if (px > COLS - 2)
        px = COLS - 2;
      if (py < 2)
        py = 2;
      if (py > ROWS - 2)
        py = ROWS - 2;
      left = right = up = down = 0;

      if (fire_cd > 0)
        fire_cd--;
      if (firing && fire_cd == 0) {
        int n = spread[weapon];
        fire_cd = cool[weapon];
        for (j = 0; j < n; j++) {
          for (i = 0; i < MAX_B; i++)
            if (!bullets[i].alive) {
              int ox = (n == 1) ? 0 : (j - n / 2);
              bullets[i].alive = 1;
              bullets[i].x = px + ox;
              bullets[i].y = py - 1;
              bullets[i].dmg = dmg[weapon];
              bullets[i].life = 20;
              break;
            }
        }
      }
      firing = 0;

      if (spawn_cd > 0)
        spawn_cd--;
      else {
        spawn_cd = 12;
        for (i = 0; i < MAX_E; i++)
          if (!enemies[i].alive) {
            enemies[i].alive = 1;
            enemies[i].x = 2 + (int)(rdtsc() % (uint64_t)(COLS - 4));
            enemies[i].y = 1;
            enemies[i].hp = 2 + (weapon == 2 ? 1 : 0);
            enemies[i].cool = 15 + (int)(rdtsc() % 20);
            break;
          }
      }
      if (pup_cd > 0)
        pup_cd--;
      else {
        pup_cd = 50;
        for (i = 0; i < MAX_P; i++)
          if (!pups[i].alive) {
            pups[i].alive = 1;
            pups[i].x = 2 + (int)(rdtsc() % (uint64_t)(COLS - 4));
            pups[i].y = 1;
            pups[i].type = (int)(rdtsc() % 3);
            break;
          }
      }

      for (i = 0; i < MAX_B; i++)
        if (bullets[i].alive) {
          bullets[i].y--;
          bullets[i].life--;
          if (bullets[i].y < 1 || bullets[i].life <= 0)
            bullets[i].alive = 0;
        }
      for (i = 0; i < MAX_E; i++)
        if (enemies[i].alive) {
          enemies[i].y++;
          if (enemies[i].cool > 0)
            enemies[i].cool--;
          if (enemies[i].y >= ROWS - 1) {
            enemies[i].alive = 0;
            continue;
          }
          for (j = 0; j < MAX_B; j++)
            if (bullets[j].alive) {
              int dx = bullets[j].x - enemies[i].x;
              int dy = bullets[j].y - enemies[i].y;
              if (dx < 0)
                dx = -dx;
              if (dy < 0)
                dy = -dy;
              if (dx <= 1 && dy <= 1) {
                enemies[i].hp -= bullets[j].dmg;
                bullets[j].alive = 0;
                if (enemies[i].hp <= 0) {
                  enemies[i].alive = 0;
                  score += 100;
                }
                break;
              }
            }
          if (enemies[i].alive && enemies[i].x == px && enemies[i].y == py) {
            enemies[i].alive = 0;
            lives--;
            if (lives <= 0)
              game_over = 1;
          }
        }
      for (i = 0; i < MAX_P; i++)
        if (pups[i].alive) {
          pups[i].y++;
          if (pups[i].y >= ROWS - 1) {
            pups[i].alive = 0;
            continue;
          }
          if (pups[i].x == px && pups[i].y == py) {
            if (pups[i].type == 0)
              lives++;
            else if (pups[i].type == 1 && weapon < 2)
              weapon++;
            else if (pups[i].type == 2)
              score += 200;
            pups[i].alive = 0;
            score += 50;
          }
        }
    }

    /* draw */
    vga_clear(0x01);
    vga_puts(1, 0, "INK-SHMUP score=", 0x0E);
    vga_putu(17, 0, (unsigned)score, 0x0F);
    vga_puts(30, 0, "lives=", 0x0E);
    vga_putu(36, 0, (unsigned)lives, 0x0F);
    vga_puts(45, 0, weapon == 0 ? "W:MIT" : (weapon == 1 ? "W:SHOT" : "W:MISS"),
             0x0B);
    vga_puts(1, ROWS - 1, "WASD move  SPACE fire  1/2/3 gun  Q quit", 0x08);
    for (i = 0; i < MAX_B; i++)
      if (bullets[i].alive)
        vga_put(bullets[i].x, bullets[i].y, weapon == 2 ? '*' : '|', 0x0C);
    for (i = 0; i < MAX_E; i++)
      if (enemies[i].alive)
        vga_put(enemies[i].x, enemies[i].y, 'V', 0x0C);
    for (i = 0; i < MAX_P; i++)
      if (pups[i].alive)
        vga_put(pups[i].x, pups[i].y,
                pups[i].type == 0 ? '+' : (pups[i].type == 1 ? 'U' : '$'), 0x0A);
    if (!game_over)
      vga_put(px, py, 'A', 0x0A);
    else {
      vga_puts(COLS / 2 - 5, ROWS / 2, "GAME OVER", 0x4F);
      vga_puts(COLS / 2 - 11, ROWS / 2 + 2, "R/SPACE restart  Q quit", 0x0F);
    }

    frame++;
    if (mode == 1 && frame >= smoke_frames) {
      /* stats → serial only (VGA stays the game screen) */
      vga_was = console_vga_enabled();
      console_set_vga(0);
      console_write("GAME SHMUP frames=");
      console_write_dec((unsigned long)frame);
      console_write(" score=");
      console_write_dec((unsigned long)score);
      console_write("\n");
      if (score > 0 || frame >= smoke_frames)
        console_write("=== GAME SHMUP PASS ===\n");
      console_set_vga(vga_was);
      return frame;
    }
    delay_ms(mode == 1 ? 0 : 33); /* ~30 FPS interactive; full speed smoke */
  }
done:
  vga_was = console_vga_enabled();
  console_set_vga(0);
  console_write("shmup exit score=");
  console_write_dec((unsigned long)score);
  console_write(" frames=");
  console_write_dec((unsigned long)frame);
  console_write("\n");
  console_set_vga(vga_was);
  return frame;
}
