#pragma once
// App-level state shared by main.cpp and the modules extracted from it.

enum AppState { APP_MENU = 0, APP_GAME };
extern AppState g_app;
extern bool     g_loading;
