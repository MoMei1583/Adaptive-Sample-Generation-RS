/**
 * main.js - 导航高亮 & 通用工具
 */
document.addEventListener('DOMContentLoaded', () => {
  // 高亮当前页面的导航链接
  const path = window.location.pathname;
  const match = path.match(/\/step\/(\d)/);
  if (match) {
    const id = 'nav-step' + match[1];
    const el = document.getElementById(id);
    if (el) el.classList.add('active');
  } else {
    // 首页高亮全部
    document.querySelectorAll('.nav-link').forEach(l => l.classList.add('active'));
  }

  // 表格 Zebra 条纹
  document.querySelectorAll('.data-table').forEach(table => {
    table.querySelectorAll('tr:nth-child(even)').forEach(row => {
      row.style.background = '#fafbfc';
    });
  });
});
