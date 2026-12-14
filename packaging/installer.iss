; Inno Setup — installateur Windows de video2drone (sans droits administrateur)
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{6F2C8B1E-5A1D-4E8B-9C3A-2D7E1B0F4A63}
AppName=video2drone
AppVersion={#AppVersion}
AppPublisher=video2drone
DefaultDirName={localappdata}\Programs\video2drone
DefaultGroupName=video2drone
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=video2drone-{#AppVersion}-setup
SetupIconFile=icone.ico
UninstallDisplayIcon={app}\video2drone.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "fr"; MessagesFile: "compiler:Languages\French.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "bureau"; Description: "Créer un raccourci sur le Bureau"; GroupDescription: "Raccourcis :"

[Files]
Source: "..\dist\video2drone\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\video2drone"; Filename: "{app}\video2drone.exe"
Name: "{autodesktop}\video2drone"; Filename: "{app}\video2drone.exe"; Tasks: bureau

[Run]
Filename: "{app}\video2drone.exe"; Description: "Lancer video2drone"; Flags: nowait postinstall skipifsilent
