package dev.moeflash.demo.extract

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.addPathNodes
import androidx.compose.ui.unit.dp

/** One stroke family (24 grid, 1.8 stroke, round ends), drawn here so the app needs no icon library. */
object Glyphs {
    private fun icon(name: String, d: String) = ImageVector.Builder(name, 24.dp, 24.dp, 24f, 24f)
        .addPath(
            pathData = addPathNodes(d), fill = null, stroke = SolidColor(Color.Black), strokeLineWidth = 1.8f,
            strokeLineCap = StrokeCap.Round, strokeLineJoin = StrokeJoin.Round,
        ).build()

    val Receipt = icon("receipt", "M6 3h12v18l-2-1.5-2 1.5-2-1.5-2 1.5-2-1.5-2 1.5z M9 8h6 M9 12h6 M9 16h3")
    val Event = icon("event", "M4 6h16v14H4z M4 10h16 M8 3v5 M16 3v5")
    val Contact = icon("contact", "M12 12a4 4 0 1 0 0-8a4 4 0 1 0 0 8z M4 21c0-4 4-6 8-6s8 2 8 6")
    val Parcel = icon("parcel", "M3 7l9-4 9 4v10l-9 4-9-4z M3 7l9 4 9-4 M12 11v10")
    val Recipe = icon("recipe", "M3 11h18c0 5-4 9-9 9s-9-4-9-9z M8 3c-1 1.5 1 2.5 0 5 M12 3c-1 1.5 1 2.5 0 5 M16 3c-1 1.5 1 2.5 0 5")
    val Auto = icon("auto", "M12 3v4 M12 17v4 M3 12h4 M17 12h4 M6 6l2.5 2.5 M15.5 15.5L18 18 M6 18l2.5-2.5 M15.5 8.5L18 6")
    val Braces = icon("braces", "M9 4c-2 0-3 1-3 3v2c0 1.5-.8 3-2 3c1.2 0 2 1.5 2 3v2c0 2 1 3 3 3 M15 4c2 0 3 1 3 3v2c0 1.5.8 3 2 3c-1.2 0-2 1.5-2 3v2c0 2-1 3-3 3")
    val Card = icon("card", "M4 5h16v14H4z M8 9h8 M8 13h5")
    val Copy = icon("copy", "M8 8h12v12H8z M16 8V4H4v12h4")
    val Share = icon("share", "M18 8a3 3 0 1 0 0-6a3 3 0 1 0 0 6z M6 15a3 3 0 1 0 0-6a3 3 0 1 0 0 6z M18 22a3 3 0 1 0 0-6a3 3 0 1 0 0 6z M8.6 13.5l6.8 4 M15.4 6.5l-6.8 4")
    val Save = icon("save", "M6 3h12v18l-6-4-6 4z")
    val Back = icon("back", "M15 5l-7 7 7 7")
    val Close = icon("close", "M6 6l12 12 M18 6L6 18")
    val Shelf = icon("shelf", "M4 4h16v6H4z M4 14h16v6H4z M9 7h6 M9 17h6")
    val Flag = icon("flag", "M12 4l9 16H3z M12 10v4 M12 17v.5")
    val Check = icon("check", "M5 12l5 5 9-10")
    val Trash = icon("trash", "M4 7h16 M9 7V4h6v3 M6 7l1 13h10l1-13")
    val Arrow = icon("arrow", "M5 12h14 M13 6l6 6-6 6")

    fun of(t: DocType) = when (t) {
        DocType.RECEIPT -> Receipt
        DocType.EVENT -> Event
        DocType.CONTACT -> Contact
        DocType.SHIPMENT -> Parcel
        DocType.RECIPE -> Recipe
    }
}
