package org.rubigdata

import org.apache.spark.sql.{SparkSession}
import org.apache.spark.sql.functions._
import org.jsoup.Jsoup
import collection.JavaConverters._
import org.apache.hadoop.fs.{FileSystem, Path}

object RUBigDataApp {
  def main(args: Array[String]) {
    val warcfile = "hdfs:///100-warcs"
    val spark = SparkSession.builder
      .appName("AccessibilityAnalysis")
      .config("spark.executor.memory", "7g")
      .config("spark.driver.memory", "7g")
      .config("spark.executor.memoryOverhead", "4g")
      .config("spark.driver.memoryOverhead", "4g")
      .config("spark.yarn.queue", "gold")
      .getOrCreate()
    import spark.implicits._

    
    val unfiltered = spark.read
      .format("org.rubigdata.warc")
      .option("parseHTTP", true)
      .load(warcfile)
      .drop("httpContentType")
      .filter($"warcType" === "response")

    val unprocessedCount = unfiltered.count
    println(s"Raw response pages: $unprocessedCount")
 

    val httpRecords = unfiltered
      .filter(
            lower($"httpHeaders.`Content-Type`"(0))
              .startsWith("text/html")
      )
      .filter(length($"httpBody") > 100)
      .dropDuplicates("warcTargetUri")
      .cache()

    val processedCount = httpRecords.count
    println(s"After HTML filters   : $processedCount")
    println(s"Pages filtered out   : ${unprocessedCount - processedCount}")

    
    val countImages = udf { html: String =>
      Jsoup.parse(html).select("img").size
    }
    val allImagesHaveAlt = udf { html: String =>
      val imgs = Jsoup.parse(html).select("img").asScala
      imgs.nonEmpty && imgs.forall(img => img.hasAttr("alt") && img.attr("alt").trim.nonEmpty)
    }
    val hasLandmarks = udf { html: String =>
          val doc = Jsoup.parse(html)
          !doc.select("header, nav, main, footer, aside").isEmpty 
    }
    val hasLang = udf { html: String =>
        if (html == null) false
        else Jsoup.parse(html).select("html[lang]").size > 0
    }

    val hasSkipLink = udf { html: String =>
      val doc = Jsoup.parse(html)
      // here i’m checking for any <a class="skip-link"> or any link whose href starts with “#” 
      !doc.select("a.skip-link, a[href^='#']").isEmpty
    }

    val hasTabindex = udf { html: String =>
      Jsoup.parse(html).select("[tabindex]").size > 0
    }
    val hasAudio = udf { html: String =>
      Jsoup.parse(html).select("audio[controls], video[controls]").size > 0
    }

    val annotated = httpRecords
      .withColumn("imageCount",     countImages($"httpBody"))
      .withColumn("allHaveAlt",     allImagesHaveAlt($"httpBody"))
      .withColumn("hasLandmarks",   hasLandmarks($"httpBody"))
      .withColumn("hasLang",        hasLang($"httpBody"))
      .withColumn("hasSkipLink",    hasSkipLink($"httpBody"))
      .withColumn("hasTabindex",    hasTabindex($"httpBody"))
      .withColumn("hasAudioCtrl",   hasAudio($"httpBody"))
      .cache()

  
    val analysis = annotated.agg(
      sum(when($"imageCount" === 0, 1).otherwise(0)).alias("pagesWithNoImages"),
      round(avg("imageCount"), 2).alias("avgImageCount"),
      sum(when($"allHaveAlt", 1).otherwise(0)).alias("pagesWithAltAttr"),
      sum(when(!$"allHaveAlt", 1).otherwise(0)).alias("pagesWithNoAltAttr"),
      sum(when($"hasLandmarks", 1).otherwise(0)).alias("pagesWithLandmarks"),
      sum(when($"hasLang", 1).otherwise(0)).alias("pagesWithLang"),
      sum(when($"hasSkipLink", 1).otherwise(0)).alias("pagesWithSkipLink"),
      sum(when($"hasTabindex", 1).otherwise(0)).alias("pagesWithTabindex"),
      sum(when($"hasAudioCtrl", 1).otherwise(0)).alias("pagesWithAudioCtrl")
    )

  
    val output = analysis
      .withColumn("initialPageCount",   lit(unprocessedCount))
      .withColumn("processedPageCount", lit(processedCount))

   
    val summaryRow = output.collect()(0)
    val lines: Seq[String] = summaryRow.schema.fieldNames
      .zip(summaryRow.toSeq)
      .map { case (name, value) => s"$name: $value" }

    val linesRdd = spark.sparkContext.parallelize(lines, numSlices = 1)
    val outPath = new Path("hdfs:///user/s1115571/10warcs")
    FileSystem.get(spark.sparkContext.hadoopConfiguration).delete(outPath, /*recursive=*/ true)
    linesRdd.saveAsTextFile(outPath.toString)

    spark.stop()
  }
}
