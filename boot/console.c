#include "console.h"

static volatile unsigned short *vga = (volatile unsigned short *)0xB8000;
static int cx, cy;
static unsigned short attr = 0x0F00;
static int vga_on = 1;

static inline void outb(unsigned short port, unsigned char val) {
  __asm__ __volatile__("outb %0, %1" : : "a"(val), "Nd"(port));
}

static inline unsigned char inb(unsigned short port) {
  unsigned char ret;
  __asm__ __volatile__("inb %1, %0" : "=a"(ret) : "Nd"(port));
  return ret;
}

static void serial_out(char c) {
  while ((inb(0x3FD) & 0x20) == 0) {
  }
  outb(0x3F8, (unsigned char)c);
}

void console_set_vga(int enabled) { vga_on = enabled ? 1 : 0; }

int console_vga_enabled(void) { return vga_on; }

void console_vga_clear(unsigned char color) {
  int i;
  unsigned short cell = (unsigned short)' ' | ((unsigned short)color << 8);
  for (i = 0; i < 80 * 25; i++)
    vga[i] = cell;
  cx = cy = 0;
}

void console_init(void) {
  int i;
  cx = cy = 0;
  vga_on = 1;
  for (i = 0; i < 80 * 25; i++)
    vga[i] = attr | ' ';
  outb(0x3F9, 0x00);
  outb(0x3FB, 0x03);
  outb(0x3F8, '!'); /* early ping */
}

void console_putc(char c) {
  serial_out(c);
  if (!vga_on)
    return;
  if (c == '\n') {
    cx = 0;
    cy++;
  } else if (c == '\r') {
    cx = 0;
  } else {
    if (cx >= 80) {
      cx = 0;
      cy++;
    }
    if (cy >= 25) {
      int i;
      for (i = 0; i < 80 * 24; i++)
        vga[i] = vga[i + 80];
      for (i = 80 * 24; i < 80 * 25; i++)
        vga[i] = attr | ' ';
      cy = 24;
    }
    vga[cy * 80 + cx] = attr | (unsigned char)c;
    cx++;
  }
}

void console_write(const char *s) {
  if (!s)
    return;
  while (*s)
    console_putc(*s++);
}

void console_write_hex64(unsigned long long v) {
  static const char *hex = "0123456789abcdef";
  char buf[17];
  int i;
  buf[16] = 0;
  for (i = 15; i >= 0; i--) {
    buf[i] = hex[v & 0xf];
    v >>= 4;
  }
  console_write(buf);
}

void console_write_dec(unsigned long v) {
  char buf[21];
  int i = 20;
  buf[i] = 0;
  if (v == 0) {
    console_putc('0');
    return;
  }
  while (v && i > 0) {
    buf[--i] = (char)('0' + (v % 10));
    v /= 10;
  }
  console_write(buf + i);
}
